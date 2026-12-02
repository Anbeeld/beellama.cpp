'use strict';

const { setTimeout: sleep } = require('node:timers/promises');

const compilerName = /^(?:macOS arm64 Metal|Ubuntu (?:x64|arm64) CPU|Ubuntu x64 (?:Vulkan|ROCm|SYCL|CUDA [0-9]+(?:\.[0-9]+)*)|Windows x64 (?:CPU|SYCL|Vulkan|HIP\/Radeon|CUDA [0-9]+(?:\.[0-9]+)*))$/;
const queueFailure = 'The job was not acquired by Runner of type hosted even after multiple attempts';
const queueRetryMarker = 'BEELLAMA_RELEASE_QUEUE_RETRY:';
const maxRunAttempts = 10;
const incompletePrefixes = [
    'BEELLAMA_BUILD_INCOMPLETE:',
    'The hosted runner lost communication with the server.',
];

function validate(inputs, runId) {
    const safeVersion = /^v[0-9][0-9A-Za-z._-]*$/;
    if (!inputs || typeof inputs.source_ref !== 'string' || !safeVersion.test(inputs.source_ref) ||
        typeof inputs.source_sha !== 'string' || !/^[0-9a-f]{40}$/.test(inputs.source_sha)) {
        throw new Error('Invalid release source inputs.');
    }
    let publish;
    if (inputs.publish_release === true || inputs.publish_release === 'true') publish = true;
    else if (inputs.publish_release === false || inputs.publish_release === 'false') publish = false;
    else throw new Error('publish_release must be a boolean.');
    if (publish ? inputs.tag_name !== inputs.source_ref : inputs.tag_name !== `preview-${inputs.source_ref}`) {
        throw new Error('Release tag does not match the source and publication mode.');
    }
    const attempt = inputs.retry_attempt ?? '0';
    if (typeof attempt !== 'string' || !/^[012]$/.test(attempt)) {
        throw new Error('retry_attempt must be 0, 1, or 2.');
    }
    const suppliedRoot = inputs.retry_root ?? '';
    if (typeof suppliedRoot !== 'string' || (suppliedRoot !== '' && !/^[1-9][0-9]*$/.test(suppliedRoot)) ||
        (attempt !== '0' && suppliedRoot === '')) {
        throw new Error('Retries require a numeric retry_root.');
    }
    const root = suppliedRoot || String(runId);
    if (!/^[1-9][0-9]*$/.test(root)) throw new Error('Invalid workflow run ID.');
    return { publish, attempt: Number(attempt), root };
}

// Explicit pagination keeps every request bounded and lets API failures fail the gate closed.
async function pages(method, args, collection) {
    const items = [];
    for (let page = 1; ; page++) {
        const { data } = await method({ ...args, per_page: 100, page });
        const batch = collection ? data[collection] : data;
        items.push(...batch);
        if (batch.length < 100) return items;
    }
}

async function retryState(github, repoArgs, run, inputs, { publish, attempt, root }) {
    if (!run.created_at || !Number.isFinite(Date.parse(run.created_at))) {
        throw new Error('Current run has no valid creation time for the retry search.');
    }
    // Include finished children to cover manual reruns of an earlier run in the chain.
    const runs = await pages(github.rest.actions.listWorkflowRuns, {
        ...repoArgs, workflow_id: 'release.yml', event: 'workflow_dispatch', branch: 'main',
        created: `>=${run.created_at}`,
    }, 'workflow_runs');
    const mainDispatches = runs.filter(run => run.head_branch === 'main' && run.event === 'workflow_dispatch');
    const baseTitle = `Build ${inputs.source_ref} Preview`;
    const superseded = !publish && mainDispatches.some(other => Number(other.id) > Number(run.id) &&
        (other.display_title === baseTitle || other.display_title?.startsWith(`${baseTitle} [chain `)));
    const hasChild = mainDispatches.some(other => {
        const suffix = / \[chain ([1-9][0-9]*) attempt ([012])\]$/.exec(other.display_title ?? '');
        return suffix && suffix[1] === root && Number(suffix[2]) > attempt;
    });
    return { superseded, hasChild };
}

async function sourceCurrent(github, repoArgs, inputs, publish) {
    if (publish) return true;
    const { data } = await github.rest.repos.getBranch({ ...repoArgs, branch: inputs.source_ref });
    return data.commit.sha === inputs.source_sha;
}

async function stableSourceCurrent(github, repoArgs, inputs) {
    const { data } = await github.rest.git.getRef({ ...repoArgs, ref: `tags/${inputs.tag_name}` });
    let tag = data.object;
    while (tag.type === 'tag') {
        const { data } = await github.rest.git.getTag({ ...repoArgs, tag_sha: tag.sha });
        tag = data.object;
    }
    if (tag.type !== 'commit' || tag.sha !== inputs.source_sha) return false;
    const { data: branch } = await github.rest.repos.getBranch({ ...repoArgs, branch: inputs.source_ref });
    for (const basehead of [`${tag.sha}...main`, `${branch.commit.sha}...${tag.sha}`]) {
        const { data } = await github.rest.repos.compareCommitsWithBasehead({ ...repoArgs, basehead });
        if (data.status !== 'ahead' && data.status !== 'identical') return false;
    }
    return true;
}

async function jobAnnotations(github, repoArgs, job) {
    if (!job.check_run_url) return [];
    const id = /\/check-runs\/([0-9]+)$/.exec(job.check_run_url);
    if (!id) throw new Error('Job has an invalid check-run URL.');
    return pages(github.rest.checks.listAnnotations, { ...repoArgs, check_run_id: Number(id[1]) });
}

module.exports = async function retryRelease({ github, context, core, inputs, results }) {
    core.setOutput('proceed', 'false');
    const release = validate(inputs, context.runId);
    const { publish, attempt, root } = release;
    if (!results || typeof results !== 'object' || Array.isArray(results) || Object.keys(results).length === 0 ||
        Object.values(results).some(value => !value || typeof value.result !== 'string')) {
        throw new Error('Dependency results must be a nonempty needs mapping.');
    }
    const { owner, repo } = context.repo;
    const repoArgs = { owner, repo };
    const runArgs = { ...repoArgs, run_id: context.runId };
    const getCurrent = async () => (await github.rest.actions.getWorkflowRun(runArgs)).data;
    const cancelled = run => run.conclusion === 'cancelled' || run.status === 'cancelled';
    const current = await getCurrent();
    if (cancelled(current)) return;
    const { superseded, hasChild } = await retryState(github, repoArgs, current, inputs, release);
    if (superseded || !await sourceCurrent(github, repoArgs, inputs, publish)) return;
    if (Object.values(results).every(value => value.result === 'success')) {
        // Native reruns reuse the earlier successful publication metadata job.
        if (publish && current.run_attempt > 1 && !await stableSourceCurrent(github, repoArgs, inputs)) {
            throw new Error('Stable release source no longer meets the publication ref checks.');
        }
        if (!cancelled(await getCurrent())) core.setOutput('proceed', 'true');
        return;
    }
    if (hasChild) return;

    const jobs = await pages(github.rest.actions.listJobsForWorkflowRun, { ...runArgs, filter: 'latest' }, 'jobs');
    const failedBuilds = jobs.filter(job => compilerName.test(job.name) && job.conclusion !== 'success');
    let queueFailures = 0;
    let incomplete = false;
    for (const job of failedBuilds) {
        if (job.conclusion === 'timed_out') incomplete = true;
        // Positive worker evidence is useful even when the job itself was cancelled.
        const annotations = await jobAnnotations(github, repoArgs, job);
        if (job.conclusion === 'cancelled' && job.steps?.length === 0 &&
            annotations.some(annotation => annotation.message?.startsWith(queueFailure))) {
            queueFailures++;
        } else if (annotations.some(annotation => typeof annotation.message === 'string' &&
            incompletePrefixes.some(prefix => annotation.message.startsWith(prefix)))) {
            incomplete = true;
        }
    }
    if (!incomplete && queueFailures === 0) return;
    if (cancelled(await getCurrent()) || !await sourceCurrent(github, repoArgs, inputs, publish)) return;
    if (queueFailures > 0 && queueFailures === failedBuilds.length && results['release-meta']?.result === 'success' &&
        current.run_attempt < maxRunAttempts) {
        // A release dispatched by GITHUB_TOKEN does not trigger a workflow_run watcher.
        if (current.run_attempt === 1) {
            await github.rest.actions.createWorkflowDispatch({
                ...repoArgs, workflow_id: 'release-queue-retry.yml', ref: 'main',
                inputs: { run_id: String(context.runId), run_attempt: String(current.run_attempt) },
            });
        }
        core.notice(queueRetryMarker + JSON.stringify(inputs));
        return;
    }
    if (attempt >= 2) return;
    await github.rest.actions.createWorkflowDispatch({
        ...repoArgs, workflow_id: 'release.yml', ref: 'main',
        inputs: {
            source_ref: inputs.source_ref,
            source_sha: inputs.source_sha,
            tag_name: inputs.tag_name,
            publish_release: String(publish),
            retry_attempt: String(attempt + 1),
            retry_root: root,
        },
    });
};

module.exports.retryQueue = async function retryQueue({ github, context, core, wait = () => sleep(30_000) }) {
    const { inputs: dispatch, repository } = context.payload;
    if (!/^[1-9][0-9]*$/.test(dispatch.run_id) || !Number.isSafeInteger(Number(dispatch.run_id)) ||
        !/^[1-9]$/.test(dispatch.run_attempt)) throw new Error('Invalid release run ID or attempt.');
    const repoArgs = context.repo;
    const runId = Number(dispatch.run_id);
    const runArgs = { ...repoArgs, run_id: runId };
    const getRun = async () => (await github.rest.actions.getWorkflowRun(runArgs)).data;
    let run = await getRun();
    if (run.path !== '.github/workflows/release.yml' || run.head_branch !== 'main' ||
        run.event !== 'workflow_dispatch' || run.head_repository?.id !== repository.id) return;
    let runAttempt = Number(dispatch.run_attempt);
    // The dispatching release gate is still running when it starts this workflow.
    while (run.run_attempt === runAttempt && run.status !== 'completed') {
        await wait();
        run = await getRun();
    }
    while (run.run_attempt === runAttempt && runAttempt < maxRunAttempts &&
        run.status === 'completed' && run.conclusion === 'failure') {
        const jobs = await pages(github.rest.actions.listJobsForWorkflowRunAttempt,
            { ...runArgs, attempt_number: runAttempt }, 'jobs');
        const gate = jobs.find(job => job.name === 'Check incomplete builds' && job.conclusion === 'success');
        if (!gate) return;
        const notice = (await jobAnnotations(github, repoArgs, gate)).find(annotation =>
            annotation.message?.startsWith(queueRetryMarker));
        if (!notice) return;
        const inputs = JSON.parse(notice.message.slice(queueRetryMarker.length));
        const release = validate(inputs, runId);
        const { superseded, hasChild } = await retryState(github, repoArgs, run, inputs, release);
        if (superseded || hasChild || !await sourceCurrent(github, repoArgs, inputs, release.publish)) return;
        const latest = await getRun();
        if (latest.run_attempt !== runAttempt || latest.status !== 'completed' || latest.conclusion !== 'failure') return;

        core.info(`Rerunning failed jobs in release run ${runId} for attempt ${runAttempt + 1}/${maxRunAttempts}.`);
        await github.rest.actions.reRunWorkflowFailedJobs(runArgs);
        runAttempt++;
        do {
            await wait();
            run = await getRun();
        } while (run.run_attempt < runAttempt || (run.run_attempt === runAttempt && run.status !== 'completed'));
    }
};
