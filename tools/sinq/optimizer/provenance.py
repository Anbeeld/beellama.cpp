"""Exact immutable candidate-to-tensor assignments within one permitted run."""


def candidate_for(run,store,name,key):
    record=run['tensors'].get(name)
    if record is None:
        raise ValueError('tensor is not permitted by the current candidate run: '+name)
    permitted={record['stock'],*[item['candidate_id'] for item in record['candidates']]}
    if key not in permitted:
        raise ValueError('candidate is not permitted for named tensor in current run: '+name)
    if record.get('locked') and key!=record['locked']:
        raise ValueError('candidate violates locked assignment: '+name)
    expected = dict(source_sha256=run['source_sha256'],tensor_name=name,
                    recipe_sha256=run['recipe_sha256'],imatrix_sha256=run['imatrix_sha256'])
    if 'inventory' in run:
        from .generation_state import _common
        from .generate import provenance
        spec = None if key==record['stock'] else next(
            item['parameters'] for item in record['candidates'] if item['candidate_id']==key)
        detail = run['inventory'][name]
        expected = provenance(_common(detail,run,run['producer']),spec)
    candidate = store.get(key,expected=expected)
    if 'inventory' in run and key==record['stock'] and candidate.payload.name!=detail['stock_sha256']:
        raise ValueError('stock candidate payload mismatch')
    return candidate
