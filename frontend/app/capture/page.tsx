"use client";
import { useCallback, useEffect, useState } from 'react';

const API_URL = "http://localhost:8000";

type Split = "train" | "test";
type Brick = { brick: string; split: Split; pictures: number; image: string };
type Counts = Record<string, Record<Split, { bricks: number; pictures: number }>>;
type Status = {
    active: boolean;
    part: string | null;
    saved: number;
    skipped: number;
    in_training_parts: boolean | null;
    counts: Counts;
    recent: Brick[];
};

export default function CapturePage() {
    const [part, setPart] = useState("3001");
    const [testOnly, setTestOnly] = useState(false);
    const [status, setStatus] = useState<Status | null>(null);
    const [message, setMessage] = useState<string | null>(null);

    const refresh = useCallback(async () => {
        try {
            const res = await fetch(`${API_URL}/capture/status?part=${encodeURIComponent(part)}`);
            if (res.ok) setStatus(await res.json());
        } catch {
            setStatus(null);
        }
    }, [part]);

    useEffect(() => {
        const first = setTimeout(refresh, 0);
        const timer = setInterval(refresh, 1000);
        return () => {
            clearTimeout(first);
            clearInterval(timer);
        };
    }, [refresh]);

    const send = async (path: string, method: 'POST' | 'DELETE') => {
        try {
            const res = await fetch(`${API_URL}${path}`, { method });
            const data = await res.json();
            setMessage(res.ok ? data.message ?? null : data.detail);
        } catch {
            setMessage("Vision API is offline");
        }
        refresh();
    };

    const active = status?.active ?? false;

    return (
        <main className="min-h-screen bg-zinc-950 text-zinc-50 p-6">
            <div className="max-w-6xl mx-auto grid grid-cols-1 lg:grid-cols-3 gap-6">
                <section className="lg:col-span-2 space-y-6">
                    <div>
                        <h2 className="text-2xl font-bold mb-2">Capture Photos</h2>
                        <p className="text-sm text-zinc-400">
                            Pictures from your own belt help recognition most. Pick a part, press Start, and run 20 or more of those
                            bricks past the camera, in different colours and lying in different ways. Capture every part you train on.
                        </p>
                    </div>

                    <div className="bg-zinc-900 rounded-xl border border-zinc-800 p-6">
                        <div className="flex flex-wrap gap-4 items-end">
                            <div>
                                <label htmlFor="capture-part" className="text-xs text-zinc-400 block mb-1">Part number</label>
                                <input
                                    id="capture-part"
                                    value={active && status?.part ? status.part : part}
                                    disabled={active}
                                    onChange={(e) => setPart(e.target.value.trim())}
                                    className="w-40 bg-zinc-950 border border-zinc-800 rounded px-3 py-2 text-sm font-mono disabled:opacity-50"
                                />
                            </div>
                            {active ? (
                                <button onClick={() => send('/capture/stop', 'POST')} className="bg-red-600 hover:bg-red-500 px-6 py-2 rounded-lg text-sm font-bold">
                                    Stop
                                </button>
                            ) : (
                                <button
                                    onClick={() => send(`/capture/start?part=${encodeURIComponent(part)}&test_only=${testOnly}`, 'POST')}
                                    className="bg-emerald-600 hover:bg-emerald-500 px-6 py-2 rounded-lg text-sm font-bold"
                                >
                                    Start
                                </button>
                            )}
                            {active && <span className="text-sm text-emerald-400">{status?.saved} bricks saved</span>}
                        </div>
                        <label className="flex items-center gap-2 mt-4 text-sm text-zinc-300">
                            <input type="checkbox" checked={testOnly} disabled={active} onChange={(e) => setTestOnly(e.target.checked)} />
                            Keep all of these for testing (use bricks you have not captured before, for an honest score)
                        </label>
                        {message && <p className="mt-4 text-sm text-amber-300">{message}</p>}
                        {active && status!.skipped > 0 && (
                            <p className="mt-4 text-sm text-amber-300">{status!.skipped} bricks were skipped: never fully in view, or touching another.</p>
                        )}
                        {status?.recent.length ? !status.in_training_parts && (
                            <p className="mt-4 text-sm text-amber-300">{status.part} is not in your list of parts to learn. Add it in Settings.</p>
                        ) : null}
                    </div>

                    {status && status.recent.length > 0 && (
                        <div className="bg-zinc-900 rounded-xl border border-zinc-800 p-6">
                            <h3 className="text-sm font-medium text-zinc-300 mb-1">Newest bricks of {status.part}</h3>
                            <p className="text-xs text-zinc-400 mb-4">Delete anything that is not this part: hands, two bricks at once, wrong bricks.</p>
                            <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
                                {status.recent.map((b) => (
                                    <div key={`${b.split}/${b.brick}`} className="bg-zinc-950 rounded-lg border border-zinc-800 overflow-hidden">
                                        <img src={`data:image/jpeg;base64,${b.image}`} alt={`Captured brick ${b.brick}`} className="w-full aspect-square object-cover" />
                                        <div className="flex justify-between items-center p-2 text-xs">
                                            <span className="text-zinc-400">{b.pictures} pictures, {b.split === 'test' ? 'test' : 'training'}</span>
                                            <button
                                                onClick={() => send(`/capture/${b.split}/${status.part}/${b.brick}`, 'DELETE')}
                                                aria-label={`Delete brick ${b.brick}`}
                                                className="text-red-400 hover:text-red-300 font-bold px-2 py-1"
                                            >
                                                Delete
                                            </button>
                                        </div>
                                    </div>
                                ))}
                            </div>
                        </div>
                    )}
                </section>

                <section className="space-y-6">
                    <div className="bg-zinc-900 rounded-xl border border-zinc-800 overflow-hidden">
                        <img src={`${API_URL}/video/stream`} alt="Live camera" className="w-full" />
                    </div>
                    <div className="bg-zinc-900 rounded-xl border border-zinc-800 p-6">
                        <h3 className="text-sm font-medium text-zinc-300 mb-4">Saved so far</h3>
                        {status && Object.keys(status.counts).length > 0 ? (
                            <table className="w-full text-sm">
                                <thead>
                                    <tr className="text-xs text-zinc-400 text-left">
                                        <th className="pb-2">Part</th>
                                        <th className="pb-2 text-right">Training bricks</th>
                                        <th className="pb-2 text-right">Test bricks</th>
                                    </tr>
                                </thead>
                                <tbody>
                                    {Object.entries(status.counts).map(([id, c]) => (
                                        <tr key={id} className="border-t border-zinc-800">
                                            <td className="py-2 font-mono">{id}</td>
                                            <td className="py-2 text-right">{c.train.bricks}</td>
                                            <td className="py-2 text-right">{c.test.bricks}</td>
                                        </tr>
                                    ))}
                                </tbody>
                            </table>
                        ) : (
                            <p className="text-sm text-zinc-400">Nothing yet.</p>
                        )}
                    </div>
                </section>
            </div>
        </main>
    );
}
