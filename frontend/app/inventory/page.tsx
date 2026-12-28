"use client";
import { useCallback, useEffect, useState } from 'react';

const API_URL = "http://localhost:8000";

type Part = { part: string; name: string | null; color: string | null; count: number; unsure: number; boxes: { box: number; count: number }[] };
type Suggestion = { part: string; name: string; image: string };
type Item = { id: number; box: number; part: string; name: string | null; color: string | null; unsure: number; confidence: number; alternatives: string[]; has_image: number; suggestions: Suggestion[] | null };
type Box = { id: number; count: number; capacity: number; status: string };
type Plan = { boxes: { box: number; items: Item[] }[]; missing: Record<string, number> };
type Sorting = {
    active: boolean;
    added: number;
    checked: number;
    box_changes: { full: number; next: number }[];
    current_box: Box | null;
    recent: Item[];
    finder: { waiting: number; asked: number; message: string | null };
    error: string | null;
};
type View = { title: string; query: string };

const card = "bg-zinc-900 rounded-xl border border-zinc-800 p-6";
const input = "bg-zinc-950 border border-zinc-800 rounded px-3 py-2 text-sm text-zinc-200";
const quiet = "bg-zinc-800 hover:bg-zinc-700 text-zinc-200 px-3 py-1.5 rounded text-xs font-bold";

async function call(path: string, method = 'GET', body?: unknown) {
    const res = await fetch(`${API_URL}${path}`, {
        method,
        headers: body ? { 'Content-Type': 'application/json' } : undefined,
        body: body ? JSON.stringify(body) : undefined,
    });
    const data = await res.json();
    if (!res.ok) throw new Error(typeof data.detail === 'string' ? data.detail : "The request was not understood");
    return data;
}

/** Reads "3001 red x2, 3020" as { "3001 red": 2, "3020": 1 }. */
function parseList(text: string) {
    const wanted: Record<string, number> = {};
    for (const line of text.split(/[\n,;]+/)) {
        const match = line.trim().match(/^([A-Za-z0-9_-]+(?:\s+[A-Za-z]{2,})*)(?:\s+x?\s*(\d+))?$/);
        const key = match?.[1].replace(/\s+/g, " ").toLowerCase();
        if (match && key) wanted[key] = (wanted[key] ?? 0) + Number(match[2] ?? 1);
        else if (line.trim()) throw new Error(`Cannot read "${line.trim()}". Write a part number, a colour if it matters, and how many, such as 3001 red x2`);
    }
    return wanted;
}

const label = (i: { part: string; color: string | null }) => i.color ? `${i.part} ${i.color}` : i.part;

function Picture({ item }: { item: Item }) {
    return item.has_image
        ? <img src={`${API_URL}/inventory/items/${item.id}/image`} alt={`Brick recorded as ${label(item)}`} className="w-full aspect-square object-cover" />
        : <div className="w-full aspect-square flex items-center justify-center text-xs text-zinc-500">No picture</div>;
}

export default function InventoryPage() {
    const [sorting, setSorting] = useState<Sorting | null>(null);
    const [boxes, setBoxes] = useState<Box[]>([]);
    const [parts, setParts] = useState<Part[]>([]);
    const [text, setText] = useState("");
    const [view, setView] = useState<View | null>(null);
    const [items, setItems] = useState<Item[]>([]);
    const [list, setList] = useState("");
    const [plan, setPlan] = useState<Plan | null>(null);
    const [taken, setTaken] = useState<number[]>([]);
    const [message, setMessage] = useState<string | null>(null);

    const refresh = useCallback(async () => {
        try {
            const [s, b, p, i] = await Promise.all([
                call('/sorting/status'),
                call('/inventory/boxes'),
                call(`/inventory?q=${encodeURIComponent(text)}`),
                view ? call(`/inventory/items?${view.query}`) : { items: [] },
            ]);
            setSorting(s);
            setBoxes(b.boxes);
            setParts(p.parts);
            setItems(i.items);
        } catch {
            setSorting(null);
        }
    }, [text, view]);

    useEffect(() => {
        const first = setTimeout(refresh, 100);
        const timer = setInterval(refresh, 1500);
        return () => {
            clearTimeout(first);
            clearInterval(timer);
        };
    }, [refresh]);

    const act = async (action: () => Promise<{ message?: string } | void>) => {
        try {
            const result = await action();
            setMessage(result?.message ?? null);
        } catch (e) {
            setMessage(e instanceof Error ? e.message : "Vision API is offline");
        }
        refresh();
    };

    const take = (ids: number[]) => act(async () => {
        await call('/inventory/remove', 'POST', { items: ids });
        setTaken(ids);
    });

    const correct = (item: Item) => {
        const answer = window.prompt("Right part number and colour for this brick, such as 3001 red:", item.part === "Unknown" ? "" : label(item));
        const [part, ...color] = (answer ?? "").trim().split(/\s+/);
        if (part) act(() => call(`/inventory/items/${item.id}/correct`, 'POST', { part, color: color.join(" ") || undefined }));
    };

    const total = parts.reduce((n, p) => n + p.count, 0);
    const unsure = parts.reduce((n, p) => n + p.unsure, 0);
    const box = sorting?.current_box;
    const change = sorting?.box_changes.at(-1);

    return (
        <main className="min-h-screen bg-zinc-950 text-zinc-50 p-6">
            <div className="max-w-6xl mx-auto space-y-6">
                <h2 className="text-2xl font-bold">Inventory</h2>

                {(message || sorting?.error || taken.length > 0) && (
                    <div role="status" className="rounded-lg border border-amber-500/40 bg-amber-500/10 p-4 text-sm text-amber-200 flex justify-between items-center gap-4">
                        <span>{message ?? (taken.length > 0 ? `Recorded ${taken.length} brick${taken.length > 1 ? 's' : ''} as taken out.` : `Problem while sorting: ${sorting?.error}`)}</span>
                        {taken.length > 0 && (
                            <button className={quiet} onClick={() => act(async () => { await call('/inventory/put_back', 'POST', { items: taken }); setTaken([]); })}>
                                Undo
                            </button>
                        )}
                    </div>
                )}

                <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                    <section className={card}>
                        <div className="flex justify-between items-start gap-4 mb-4">
                            <div>
                                <h3 className="font-bold mb-1">Sorting into boxes</h3>
                                <p className="text-sm text-zinc-400">
                                    {sorting?.active ? `${sorting.added} bricks recorded` : "Off. Bricks that pass are not recorded."}
                                </p>
                            </div>
                            <button
                                onClick={() => act(() => call(sorting?.active ? '/sorting/stop' : '/sorting/start', 'POST'))}
                                className={`${sorting?.active ? 'bg-red-600 hover:bg-red-500' : 'bg-emerald-600 hover:bg-emerald-500'} px-4 py-2 rounded-lg text-sm font-bold whitespace-nowrap`}
                            >
                                {sorting?.active ? 'Stop Sorting' : 'Start Sorting'}
                            </button>
                        </div>
                        {box && (
                            <>
                                <div className="flex justify-between text-sm mb-1">
                                    <span>Filling box {box.id}</span>
                                    <span className="font-mono">{box.count} / {box.capacity}</span>
                                </div>
                                <div className="h-3 bg-zinc-800 rounded-full overflow-hidden mb-4">
                                    <div className="h-full bg-emerald-500" style={{ width: `${Math.min(box.count / box.capacity, 1) * 100}%` }} />
                                </div>
                                <button className={quiet} onClick={() => act(() => call('/inventory/boxes/close', 'POST'))}>Start another box</button>
                            </>
                        )}
                        {change && <p className="mt-4 text-sm text-amber-300">Box {change.full} is full. Put box {change.next} under the belt.</p>}
                    </section>

                    <section className={card}>
                        <h3 className="font-bold mb-1">Collect a list of parts</h3>
                        <p className="text-sm text-zinc-400 mb-4">One part per line, with a colour if it matters, and how many. You get the fewest boxes to open.</p>
                        <label htmlFor="list" className="sr-only">Parts to collect</label>
                        <textarea id="list" rows={3} value={list} onChange={(e) => setList(e.target.value)} placeholder={"3001 red x4\n3020"} className={`${input} w-full font-mono mb-3`} />
                        <button
                            onClick={() => act(async () => setPlan(await call('/inventory/plan', 'POST', { parts: parseList(list) })))}
                            className="bg-blue-600 hover:bg-blue-500 px-4 py-2 rounded-lg text-sm font-bold"
                        >
                            Find Boxes
                        </button>
                        {plan && (
                            <ol className="mt-4 space-y-2 text-sm">
                                {plan.boxes.map((step) => (
                                    <li key={step.box} className="flex justify-between items-center gap-3 border-t border-zinc-800 pt-2">
                                        <span>
                                            <b>Box {step.box}:</b>{' '}
                                            {Object.entries(step.items.reduce<Record<string, number>>((n, i) => ({ ...n, [label(i)]: (n[label(i)] ?? 0) + 1 }), {}))
                                                .map(([part, n]) => `${n} × ${part}`).join(', ')}
                                            {step.items.some((i) => i.unsure) && <span className="text-amber-300"> (some unsure)</span>}
                                        </span>
                                        <button
                                            className={quiet}
                                            onClick={() => {
                                                take(step.items.map((i) => i.id));
                                                setPlan({ ...plan, boxes: plan.boxes.filter((s) => s !== step) });
                                            }}
                                        >
                                            Taken
                                        </button>
                                    </li>
                                ))}
                                {Object.entries(plan.missing).map(([part, n]) => (
                                    <li key={part} className="text-amber-300">Not in stock: {n} × {part}</li>
                                ))}
                            </ol>
                        )}
                    </section>
                </div>

                {view && (
                    <section className={card}>
                        <div className="flex justify-between items-center mb-4">
                            <h3 className="font-bold">{view.title}</h3>
                            <button className={quiet} onClick={() => setView(null)}>Close</button>
                        </div>
                        <p className="text-sm text-zinc-400 mb-4">
                            Every brick you confirm or correct teaches the sorter: {sorting?.checked ?? 0} so far. It learns from them when you{' '}
                            <a href="/training" className="text-emerald-400 hover:underline">train again</a>.
                        </p>
                        {sorting && (sorting.finder.waiting > 0 || sorting.finder.message) && (
                            <p className="text-sm text-zinc-300 mb-4">
                                {sorting.finder.message ?? `Comparing with the catalogue of parts: ${sorting.finder.waiting} waiting`}
                            </p>
                        )}
                        <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-4">
                            {items.map((item) => (
                                <div key={item.id} className={`bg-zinc-950 rounded-lg border overflow-hidden ${item.unsure ? 'border-amber-500/60' : 'border-zinc-800'}`}>
                                    <Picture item={item} />
                                    <div className="p-2 text-xs space-y-2">
                                        <div><b className="font-mono">{item.part}</b> {item.color} in box {item.box}{item.unsure ? <span className="text-amber-300"> unsure</span> : null}</div>
                                        <div className="flex flex-wrap gap-1">
                                            {item.unsure && item.part !== "Unknown" ? (
                                                <button className={quiet} onClick={() => act(() => call(`/inventory/items/${item.id}/correct`, 'POST', { part: item.part }))}>Right</button>
                                            ) : null}
                                            {item.unsure ? item.alternatives.map((part) => (
                                                <button key={part} className={quiet} title={`Record this brick as ${part}`} onClick={() => act(() => call(`/inventory/items/${item.id}/correct`, 'POST', { part }))}>{part}</button>
                                            )) : null}
                                            <button className={quiet} onClick={() => correct(item)}>Correct</button>
                                            <button className={quiet} onClick={() => take([item.id])}>Take</button>
                                        </div>
                                        {item.unsure && item.suggestions?.length ? (
                                            <div className="border-t border-zinc-800 pt-2 space-y-1">
                                                <div className="text-zinc-400">Could also be, drawn as it lay there:</div>
                                                {item.suggestions.map((s) => (
                                                    <button
                                                        key={s.part}
                                                        className="w-full flex items-center gap-2 text-left rounded bg-zinc-900 hover:bg-zinc-800 p-1"
                                                        title={`Record this brick as ${s.part}, ${s.name}`}
                                                        onClick={() => act(() => call(`/inventory/items/${item.id}/correct`, 'POST', { part: s.part }))}
                                                    >
                                                        <img src={s.image} alt="" className="w-12 h-12 rounded shrink-0" />
                                                        <span className="min-w-0">
                                                            <b className="font-mono">{s.part}</b>
                                                            <span className="block text-zinc-400 line-clamp-2">{s.name}</span>
                                                        </span>
                                                    </button>
                                                ))}
                                            </div>
                                        ) : null}
                                    </div>
                                </div>
                            ))}
                        </div>
                    </section>
                )}

                <section className={card}>
                    <div className="flex flex-wrap justify-between items-end gap-4 mb-4">
                        <div>
                            <label htmlFor="search" className="text-xs text-zinc-400 block mb-1">Search by colour, number or name</label>
                            <input id="search" type="search" value={text} onChange={(e) => setText(e.target.value)} placeholder="red 2x4" className={`${input} w-72`} />
                        </div>
                        <div className="flex items-center gap-3 text-sm text-zinc-400">
                            {total} bricks, {parts.length} kinds
                            {unsure > 0 && (
                                <button className={quiet} onClick={() => setView({ title: "Bricks to check", query: "unsure=true" })}>Check {unsure} unsure</button>
                            )}
                        </div>
                    </div>
                    {parts.length > 0 ? (
                        <div className="overflow-x-auto">
                            <table className="w-full text-sm">
                                <thead>
                                    <tr className="text-left text-xs text-zinc-400">
                                        <th className="pb-2">Part</th><th className="pb-2">Name</th><th className="pb-2">Colour</th><th className="pb-2 text-right">In stock</th><th className="pb-2 pl-6">Boxes</th>
                                    </tr>
                                </thead>
                                <tbody>
                                    {parts.map((p) => (
                                        <tr key={label(p)} className="border-t border-zinc-800">
                                            <td className="py-2">
                                                <button className="font-mono text-emerald-400 hover:underline" onClick={() => setView({ title: [p.part, p.name, p.color].filter(Boolean).join(' '), query: `part=${encodeURIComponent(p.part)}&color=${encodeURIComponent(p.color ?? '')}` })}>
                                                    {p.part}
                                                </button>
                                            </td>
                                            <td className="py-2 text-zinc-300">{p.name ?? '–'}</td>
                                            <td className="py-2 text-zinc-300">{p.color ?? 'not known'}</td>
                                            <td className="py-2 text-right">{p.count}{p.unsure > 0 && <span className="text-amber-300"> ({p.unsure} unsure)</span>}</td>
                                            <td className="py-2 pl-6 text-zinc-300">{p.boxes.map((b) => `${b.box} (${b.count})`).join(', ')}</td>
                                        </tr>
                                    ))}
                                </tbody>
                            </table>
                        </div>
                    ) : (
                        <p className="text-sm text-zinc-400">{text ? "Nothing in stock matches." : "Nothing in stock yet."}</p>
                    )}
                </section>

                <section className={card}>
                    <h3 className="font-bold mb-4">Boxes</h3>
                    <div className="flex flex-wrap gap-2">
                        {boxes.map((b) => (
                            <button key={b.id} onClick={() => setView({ title: `Box ${b.id}`, query: `box=${b.id}` })} className={`${quiet} ${b.status === 'filling' ? 'ring-1 ring-emerald-500' : ''}`}>
                                Box {b.id}: {b.count}
                            </button>
                        ))}
                        {boxes.length === 0 && <p className="text-sm text-zinc-400">No boxes yet. The first brick starts box 1.</p>}
                    </div>
                </section>
            </div>
        </main>
    );
}
