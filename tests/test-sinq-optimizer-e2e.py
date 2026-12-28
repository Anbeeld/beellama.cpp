"""Run the selection CLI and replay both exported native artifacts."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/'gguf-py')]
import gguf
from sinq_test_fixture import native_fixture
from tools.sinq.optimizer.cli import main
from tools.sinq.optimizer.kl import _kl_evaluator
from tools.sinq.optimizer.resources import file_digest
from tools.sinq.optimizer.schemas import load_config
from tools.sinq.optimizer.selection import select


def inventory(path):
    reader = gguf.GGUFReader(path)
    try:
        # Native GGUF writes all four GGML extents, including trailing singleton axes.
        tensors = {t.name:(t.shape.tolist()+[1]*(4-len(t.shape)),t.tensor_type,t.data.tobytes()) for t in reader.tensors}
        names,recipes = [reader.fields['beellama.qk_sinq.'+k].contents() for k in ('tensors','recipes')]
        return tensors,dict(zip(names,map(json.loads,recipes),strict=True))
    finally:
        reader.data._mmap.close()


def fixture(d,binaries,cuda=False):
    native_fixture(d/'source.gguf')
    (d/'text.txt').write_text('abcdefg'*6)
    (d/'types.txt').write_text(r'^blk\.0\.ffn_up\.weight$=q5_0'+'\n'+
                               r'^blk\.1\.attn_output\.weight$=q4_k'+'\n.*=f32')
    config = dict(version=1,source='source.gguf',allocation=dict(types='types.txt'),
        selection='text.txt',bin_dir=str(binaries.resolve()),
        execution=dict(backend='cuda' if cuda else 'cpu',devices=[0,1] if cuda else [],
                       context=32,batch=24,microbatch=24,threads=4,
                       cache_type_k='bf16',cache_type_v='bf16',flash_attention='on'),
        limits=dict(workspace_bytes=128<<20,scratch_bytes=256<<20,cache_bytes=128<<20,
                    max_output_bytes=256<<20,max_files=2000,timeout_seconds=120))
    path = d/'inputs.json'
    path.write_text(json.dumps(config))
    return path


def workflow(d,binaries):
    path = fixture(d,binaries)
    root = d/'run'
    args = [str(path),'--output',str(root),'--budget','2']
    from unittest.mock import patch
    from tools.sinq.optimizer.selection import Run
    generate = Run.generate
    def interrupt(run,label,spec):
        if label=='G2':
            raise InterruptedError('between donors')
        return generate(run,label,spec)
    with patch.object(Run,'generate',interrupt):
        assert main(args)!=0
    assert not list(root.glob('result-*'))
    partial = json.loads((root/'progress.json').read_text())
    assert list(partial['generated'])==['G1']
    assert [r['label'] for r in partial['ledger']]==['stock']
    commit = Run.commit
    def interrupt_pair(run,label,*args):
        commit(run,label,*args)
        if label=='G1':
            raise InterruptedError('between screens')
    with patch.object(Run,'commit',interrupt_pair):
        assert main(args)!=0
    screened = json.loads((root/'progress.json').read_text())
    assert screened['generated']['G1']==partial['generated']['G1']
    assert list(screened['generated'])==['G1','G2']
    assert screened['ledger'][:1]==partial['ledger']
    partial = screened
    assert [r['label'] for r in partial['ledger']]==['stock','G1']
    assert main(args)==0
    config = load_config(path)
    initial = select(config,root,'2')
    assert initial['ledger'][:2]==partial['ledger']
    assert len(initial['ledger'])==5 and len(initial['global_ranking'])==2
    first = Path(initial['directory'])/'selection.json'
    checksum = file_digest(first)
    middle = select(config,root,'6')
    assert middle['ledger'][:5]==initial['ledger'] and len(middle['global_ranking'])==4
    assert select(config,root,'6')==middle
    try:
        select(config,root,'2')
    except ValueError as error:
        assert str(error)=='budget smaller than committed progress'
    else:
        raise AssertionError('smaller budget accepted')
    result = select(config,root,'26')
    assert result['ledger'][:len(middle['ledger'])]==middle['ledger']
    assert result['winner_full_kld']<=middle['winner_full_kld']<=initial['winner_full_kld']
    assert result['directory']!=initial['directory'] and file_digest(first)==checksum
    assert main(args)!=0
    directory = Path(result['directory'])
    assert len(list(directory.iterdir()))==5
    model = directory/'best.gguf'
    replay = d/'reproduced.gguf'
    argv = result['replay_argv'].copy()
    argv[-3] = str(replay)
    subprocess.run(argv,cwd=directory,check=True,capture_output=True,timeout=120)
    assert inventory(model)==inventory(replay)
    loader = binaries/('llama-sinq-model.exe' if os.name=='nt' else 'llama-sinq-model')
    for target in (model,replay):
        for command in (['--load-only',target],['--forward',target,'1','3','4']):
            subprocess.run([loader,*command],env=dict(os.environ,CUDA_VISIBLE_DEVICES="-1"),check=True,capture_output=True,timeout=120)
    oracle = _kl_evaluator(config,max_tokens=256)
    score = oracle.evaluate(replay,config['selection'],root/'control/teacher.bin',force=True)
    parity = json.loads((directory/'final-selection-parity.json').read_text())
    assert score==result['winner_full_kld']==parity['score']
    assert oracle.last_execution['rows_sha256']==parity['rows_sha256']
    assert parity['scored_predictions']==42
    assert select(config,root,'26')==result
    with model.open('r+b') as stream:
        stream.write(b'bad!')
    try:
        select(config,root,'26')
    except ValueError:
        pass
    else:
        raise AssertionError('damaged closure accepted')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--bin',required=True,type=Path)
    with tempfile.TemporaryDirectory() as temp:
        workflow(Path(temp),parser.parse_args().bin)
