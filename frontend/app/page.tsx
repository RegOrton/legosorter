"use client";
import Link from 'next/link';
import { useCallback, useEffect, useState } from 'react';
import { BeltEdges } from '@/components/BeltEdges';
import { CheckBricks } from '@/components/CheckBricks';
import { PickList } from '@/components/PickList';
import { API_URL, call, count, field, label, primary, quiet, type Sorting, type Step, type StepState, type Workflow } from '@/components/api';

const STAGES: Record<string, { title: string; about: string }> = {
    setup: { title: "Set up", about: "Once, and again whenever a camera moves or the light changes" },
    teach: { title: "Teach", about: "Which parts the sorter knows, and how it learns them" },
    sort: { title: "Sort", about: "Run the belt. Every brick goes into the open box and is written down" },
    check: { title: "Check", about: "Name the bricks the sorter was not sure about. It learns from your answers" },
    find: { title: "Find", about: "Get parts back out of the boxes" },
};

const STEPS: Record<string, string> = {
    camera: "Camera", background: "Learn the empty belt", edges: "Mark the belt's edges", belt: "Ignore the belt's seams", shape: "Measure with three bricks",
    parts: "Choose the parts", photos: "Download photos of bricks", belt_videos: "Download pictures from a belt", train: "Train the sorter",
    sort: "Sort bricks", check: "Check doubtful bricks", find: "Collect parts",
};

const MARKS: Record<StepState, { text: string; style: string }> = {
    done: { text: "Done", style: "bg-emerald-500/15 text-emerald-300" },
    todo: { text: "To do", style: "bg-blue-500/20 text-blue-200" },
    running: { text: "Running", style: "bg-amber-500/20 text-amber-200" },
    recommended: { text: "Recommended", style: "bg-blue-500/10 text-blue-300" },
    optional: { text: "Optional", style: "bg-zinc-800 text-zinc-300" },
    blocked: { text: "Later", style: "bg-zinc-800 text-zinc-400" },
};

const card = "bg-zinc-900 rounded-xl border border-zinc-800 p-5 sm:p-6";

type Act = (action: () => Promise<{ message?: string } | void>) => Promise<void>;

/** Bricks are only looked at while the camera is watched. */
const watch = async (flow: Workflow) => {
    if (!flow.running) await call('/inference/start', 'POST');
};

function StepRow({ step, now, children }: { step: Step; now: boolean; children?: React.ReactNode }) {
    const mark = MARKS[step.state];
    return (
        <li className={`py-5 ${now ? 'border-l-4 border-l-blue-500 pl-4 -ml-5' : ''}`}>
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
                <h3 className="font-bold">{STEPS[step.id]}</h3>
                <span className={`text-xs font-medium px-2 py-0.5 rounded ${mark.style}`}>{mark.text}</span>
            </div>
            <p className="text-sm text-zinc-400 mt-1">{step.detail}</p>
            {step.state !== "blocked" && children && <div className="flex flex-wrap items-center gap-3 mt-3">{children}</div>}
        </li>
    );
}

function Setup({ steps, flow, act, now }: { steps: Record<string, Step>; flow: Workflow; act: Act; now?: string }) {
    const [part, setPart] = useState("3001");
    const [editing, setEditing] = useState<boolean | null>(null);
    const marking = steps.edges.state !== "blocked" && (editing ?? now === "edges");
    const main = (id: string) => (now === id ? primary : quiet);
    return (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
            <ol className="divide-y divide-zinc-800">
                <StepRow step={steps.camera} now={now === "camera"}>
                    <Link href="/settings" className={main("camera")}>Choose the camera</Link>
                </StepRow>
                <StepRow step={steps.background} now={now === "background"}>
                    <button className={main("background")} onClick={() => act(async () => { await watch(flow); return call('/inference/calibrate', 'POST'); })}>
                        {steps.background.state === "done" ? "Learn it again" : "The belt is empty"}
                    </button>
                </StepRow>
                <StepRow step={steps.edges} now={now === "edges"}>
                    {!marking && <button className={main("edges")} onClick={() => setEditing(true)}>{steps.edges.state === "done" ? "Change" : "Mark the edges"}</button>}
                </StepRow>
                <StepRow step={steps.belt} now={now === "belt"}>
                    <button className={main("belt")} onClick={() => act(async () => { await watch(flow); return call(`/inference/belt/learn${steps.belt.state === "running" ? '/stop' : ''}`, 'POST'); })}>
                        {steps.belt.state === "running" ? "Stop after one turn" : steps.belt.state === "done" ? "Watch it again" : "Watch the empty belt"}
                    </button>
                    {steps.belt.state === "recommended" && (
                        <button className={quiet} onClick={() => act(async () => { await call('/settings', 'POST', { belt_seams_checked: true }); })}>
                            My belt has no seams
                        </button>
                    )}
                </StepRow>
                <StepRow step={steps.shape} now={now === "shape"}>
                    {steps.shape.state === "running" ? (
                        <button className={quiet} onClick={() => act(() => call('/inference/camera/calibrate', 'DELETE'))}>Cancel</button>
                    ) : (
                        <>
                            <label htmlFor="three" className="text-sm text-zinc-300">Part number</label>
                            <input id="three" value={part} onChange={(e) => setPart(e.target.value.trim())} className={`${field} w-28 font-mono`} />
                            <button className={main("shape")} onClick={() => act(async () => { await watch(flow); return call(`/inference/camera/calibrate?part=${encodeURIComponent(part)}`, 'POST'); })}>
                                {steps.shape.state === "done" ? "Measure again" : "Start, then run three past"}
                            </button>
                        </>
                    )}
                </StepRow>
            </ol>
            <div>
                {steps.camera.state === "done"
                    ? <BeltEdges region={flow.belt_region} editing={marking} done={() => setEditing(false)} act={act} />
                    : <div className="aspect-video rounded-lg border border-zinc-800 bg-zinc-950 flex items-center justify-center text-zinc-400">No picture</div>}
                <p className="text-sm text-zinc-400 mt-3">
                    A second camera, the light and the finer adjustments are in <Link href="/settings" className="text-blue-300 underline">Settings</Link>.
                </p>
            </div>
        </div>
    );
}

function Teach({ steps, act, now }: { steps: Record<string, Step>; act: Act; now?: string }) {
    const [sets, setSets] = useState<Record<string, string[]>>({});
    const [level, setLevel] = useState("standard");
    const [estimate, setEstimate] = useState<string | null>(null);
    const [left, setLeft] = useState<number | null>(null);
    const training = steps.train.state === "running";

    useEffect(() => {
        call('/settings/part_sets').then(setSets).catch(() => setSets({}));
    }, []);
    useEffect(() => {
        if (!training) return;
        const timer = setInterval(() => call('/train/status').then((s) => setLeft(s.seconds_left)).catch(() => setLeft(null)), 2000);
        return () => clearInterval(timer);
    }, [training]);

    const start = () => act(async () => {
        const settings = await call('/settings');
        const epochs = level === "standard" ? `&epochs=${settings.epochs}` : '';
        return call(`/train/start?level=${level}&batch_size=${settings.batch_size}&dataset=${settings.dataset}${epochs}`, 'POST');
    });
    const minutes = left === null ? null : Math.max(Math.round(left / 60), 1);

    return (
        <ol className="divide-y divide-zinc-800">
            <StepRow step={steps.parts} now={now === "parts"}>
                {Object.entries(sets).map(([name, parts]) => (
                    <button key={name} className={quiet} disabled={training} onClick={() => act(async () => { await call('/settings', 'POST', { parts }); return { message: `${parts.length} parts chosen` }; })}>
                        {name[0].toUpperCase() + name.slice(1)} ({parts.length})
                    </button>
                ))}
                <Link href="/settings" className="text-sm text-blue-300 underline">Choose single parts</Link>
            </StepRow>
            {[["photos", "1.6 GB"], ["belt_videos", "up to 2.2 GB, not for commercial use"]].map(([id, size]) => (
                <StepRow key={id} step={steps[id]} now={now === id}>
                    {steps[id].state === "running"
                        ? <button className={quiet} onClick={() => act(() => call(`/downloads/${id}`, 'DELETE'))}>Stop</button>
                        : <button className={now === id ? primary : quiet} onClick={() => act(() => call(`/downloads/${id}`, 'POST'))}>{steps[id].state === "done" ? "Fetch again" : "Download"}</button>}
                    <span className="text-sm text-zinc-400">{size}</span>
                </StepRow>
            ))}
            <StepRow step={steps.train} now={now === "train"}>
                {training ? (
                    <>
                        <button className={quiet} onClick={() => act(() => call('/train/stop', 'POST'))}>Stop and keep what it learned</button>
                        {minutes && <span className="text-sm text-zinc-300">About {minutes >= 60 ? `${Math.floor(minutes / 60)} h ${minutes % 60} min` : `${minutes} min`} to go</span>}
                    </>
                ) : (
                    <>
                        <label htmlFor="effort" className="text-sm text-zinc-300">Effort</label>
                        <select id="effort" value={level} onChange={(e) => { setLevel(e.target.value); setEstimate(null); }} className={field}>
                            <option value="standard">Standard</option>
                            <option value="hardcore">Hardcore, takes much longer</option>
                        </select>
                        <button className={now === "train" ? primary : quiet} onClick={start}>Start training</button>
                        <button
                            className={quiet}
                            onClick={() => {
                                setEstimate("Measuring this computer");
                                call(`/train/estimate?level=${level}`).then((e) => setEstimate(e.text)).catch((e) => setEstimate(e.message));
                            }}
                        >
                            How long will it take?
                        </button>
                        {estimate && <span className="text-sm text-zinc-300">{estimate}</span>}
                    </>
                )}
                <Link href="/training" className="text-sm text-blue-300 underline">Details</Link>
            </StepRow>
        </ol>
    );
}

function Sort({ step, act }: { step: Step; act: Act }) {
    const [sorting, setSorting] = useState<Sorting | null>(null);
    const [swapped, setSwapped] = useState<number | null>(null);
    useEffect(() => {
        const load = () => call('/sorting/status').then(setSorting).catch(() => setSorting(null));
        const first = setTimeout(load, 0);
        const timer = setInterval(load, 1000);
        return () => {
            clearTimeout(first);
            clearInterval(timer);
        };
    }, []);
    const box = sorting?.current_box;
    const change = sorting?.active ? sorting.box_changes.at(-1) : undefined;

    return (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
            <div className="space-y-5">
                <p className="text-zinc-300">{step.detail}</p>
                {change && change.full !== swapped && (
                    <div role="alert" className="bg-amber-400 text-zinc-950 rounded-lg p-5">
                        <p className="text-xl font-bold">Box {change.full} is full. Put box {change.next} under the belt.</p>
                        <button className="mt-3 bg-zinc-950 text-white px-4 py-2 rounded-lg text-sm font-bold" onClick={() => setSwapped(change.full)}>It is there</button>
                    </div>
                )}
                {step.state !== "blocked" && (
                    <button
                        onClick={() => { setSwapped(null); act(() => call(sorting?.active ? '/sorting/stop' : '/sorting/start', 'POST')); }}
                        className={`${sorting?.active ? 'bg-red-600 hover:bg-red-500' : 'bg-emerald-700 hover:bg-emerald-600'} text-white w-full py-4 rounded-lg text-lg font-bold`}
                    >
                        {sorting?.active ? 'Stop sorting' : 'Start sorting'}
                    </button>
                )}
                {box && (
                    <div>
                        <div className="flex justify-between mb-2"><span className="font-bold">Box {box.id}</span><span>{box.count} of {box.capacity}</span></div>
                        <div className="h-4 bg-zinc-800 rounded overflow-hidden"><div className="h-full bg-emerald-500" style={{ width: `${Math.min(box.count / box.capacity, 1) * 100}%` }} /></div>
                        <button className={`${quiet} mt-3`} onClick={() => act(() => call('/inventory/boxes/close', 'POST'))}>Start another box now</button>
                    </div>
                )}
                {sorting?.error && <p className="text-amber-300 text-sm">Problem while sorting: {sorting.error}</p>}
            </div>
            <div>
                {step.state !== "blocked" && <img src={`${API_URL}/video/stream`} alt="What the camera sees" className="w-full rounded-lg border border-zinc-800 bg-zinc-950" />}
                {sorting && sorting.recent.length > 0 && (
                    <ul className="grid grid-cols-4 gap-2 mt-4" aria-label="Latest bricks">
                        {sorting.recent.map((i) => (
                            <li key={i.id} className={`rounded overflow-hidden bg-zinc-950 border ${i.unsure ? 'border-amber-500' : 'border-zinc-800'}`}>
                                {i.has_image ? <img src={`${API_URL}/inventory/items/${i.id}/image`} alt="" className="w-full aspect-square object-cover" /> : null}
                                <span className="block p-1.5 text-xs">{label(i)}{i.unsure ? <span className="text-amber-300"> unsure</span> : null}</span>
                            </li>
                        ))}
                    </ul>
                )}
            </div>
        </div>
    );
}

export default function WorkflowPage() {
    const [flow, setFlow] = useState<Workflow | null>(null);
    const [offline, setOffline] = useState(false);
    const [chosen, setChosen] = useState<string | null>(null);
    const [message, setMessage] = useState<{ text: string; bad: boolean } | null>(null);
    const [busy, setBusy] = useState(false);

    const refresh = useCallback(async () => {
        try {
            setFlow(await call('/workflow'));
            setOffline(false);
        } catch {
            setOffline(true);
        }
    }, []);
    useEffect(() => {
        const first = setTimeout(refresh, 0);
        const timer = setInterval(refresh, 1500);
        return () => {
            clearTimeout(first);
            clearInterval(timer);
        };
    }, [refresh]);
    useEffect(() => {
        if (!message || message.bad) return;
        const timer = setTimeout(() => setMessage(null), 6000);
        return () => clearTimeout(timer);
    }, [message]);

    const act: Act = async (action) => {
        setBusy(true);
        try {
            const result = await action();
            setMessage(result?.message ? { text: result.message, bad: false } : null);
        } catch (e) {
            setMessage({ text: e instanceof Error ? e.message : "That did not work", bad: true });
        }
        setBusy(false);
        refresh();
    };

    if (offline || !flow) {
        return (
            <main className="p-6 max-w-3xl mx-auto w-full text-zinc-50">
                <div className={`${card} mt-8`}>
                    <h2 className="text-2xl font-bold">{offline ? "The vision service does not answer" : "Connecting"}</h2>
                    {offline && (
                        <p className="text-zinc-300 mt-3">
                            Start it with <code className="bg-zinc-950 px-1.5 py-0.5 rounded">docker-compose up</code> in the folder <code className="bg-zinc-950 px-1.5 py-0.5 rounded">vision</code>.
                            On Windows, start <code className="bg-zinc-950 px-1.5 py-0.5 rounded">webcam_server.py</code> first. This page goes on by itself.
                        </p>
                    )}
                </div>
            </main>
        );
    }

    const now = flow.next;
    const current = chosen ?? now?.stage ?? "sort";
    const stage = flow.stages.find((s) => s.id === current) ?? flow.stages[0];
    const steps = Object.fromEntries(stage.steps.map((s) => [s.id, s]));
    const next = flow.stages.flatMap((s) => s.steps).find((s) => s.id === now?.step);

    return (
        <main className="p-4 sm:p-6 max-w-6xl mx-auto w-full text-zinc-50 space-y-6">
            <section className="flex flex-wrap items-center justify-between gap-4">
                <div className="min-w-0">
                    <h2 className="text-2xl font-bold">{next ? `${next.state === "running" ? 'Now' : 'Next'}: ${STEPS[next.id].toLowerCase()}` : "Everything is up to date"}</h2>
                    <p className="text-zinc-300 mt-1">{next ? next.detail : "Nothing waits for you"}</p>
                </div>
                {now && now.stage !== current && <button className={primary} onClick={() => setChosen(now.stage)}>Go there</button>}
            </section>

            <nav aria-label="Stages" className="grid grid-cols-5 gap-1 sm:gap-2">
                {flow.stages.map((s) => {
                    const open = s.steps.filter((x) => x.state === "todo" || x.state === "recommended").length;
                    const running = s.steps.some((x) => x.state === "running");
                    const blocked = s.steps.every((x) => x.state === "blocked");
                    return (
                        <button
                            key={s.id}
                            onClick={() => setChosen(s.id)}
                            aria-current={s.id === current ? "step" : undefined}
                            className={`rounded-lg px-1 py-3 sm:px-4 text-center sm:text-left border-2 ${s.id === current ? 'bg-zinc-800 border-blue-500' : 'bg-zinc-900 border-transparent hover:bg-zinc-800'}`}
                        >
                            <span className={`block font-bold text-sm sm:text-base ${blocked ? 'text-zinc-400' : ''}`}>{STAGES[s.id].title}</span>
                            <span className={`block text-xs mt-0.5 ${running ? 'text-amber-300' : open ? 'text-blue-300' : blocked ? 'text-zinc-400' : 'text-emerald-300'}`}>
                                {running ? 'Running' : blocked ? 'Later' : s.id === "sort" || s.id === "find" ? 'Ready' : open ? `${open} open` : 'Done'}
                            </span>
                        </button>
                    );
                })}
            </nav>

            {message && (
                <div role="status" className={`rounded-lg px-4 py-3 text-sm flex justify-between items-center gap-4 ${message.bad ? 'bg-red-500/15 text-red-200' : 'bg-emerald-500/15 text-emerald-200'}`}>
                    <span>{message.text}</span>
                    <button className={quiet} onClick={() => setMessage(null)}>Close</button>
                </div>
            )}

            <section className={card} aria-busy={busy}>
                <h2 className="text-xl font-bold">{STAGES[stage.id].title}</h2>
                <p className="text-sm text-zinc-400 mt-1 mb-4">{STAGES[stage.id].about}</p>
                {stage.id === "setup" && <Setup steps={steps} flow={flow} act={act} now={now?.step} />}
                {stage.id === "teach" && <Teach steps={steps} act={act} now={now?.step} />}
                {stage.id === "sort" && <Sort step={steps.sort} act={act} />}
                {stage.id === "check" && <CheckBricks act={act} />}
                {stage.id === "find" && (
                    <>
                        <p className="text-zinc-300 mb-4">{steps.find.detail}. <Link href="/inventory" className="text-blue-300 underline">Browse all</Link></p>
                        <PickList act={act} />
                    </>
                )}
            </section>
            {flow.error && current !== "sort" && <p className="text-sm text-amber-300">The camera loop reported: {flow.error}</p>}
            <p className="sr-only" aria-live="polite">{next ? `${count(1, 'step')} waiting: ${STEPS[next.id]}` : ''}</p>
        </main>
    );
}
