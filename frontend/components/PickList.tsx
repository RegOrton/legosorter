"use client";
import { useState } from 'react';
import { call, field, label, primary, quiet, type Item, type Plan } from './api';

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

const contents = (items: Item[]) =>
    Object.entries(items.reduce<Record<string, number>>((n, i) => ({ ...n, [label(i)]: (n[label(i)] ?? 0) + 1 }), {}))
        .map(([part, n]) => `${n} × ${part}`).join(', ');

/** Which boxes to open for a list of parts, and recording that they were taken out. */
export function PickList({ act }: { act: (action: () => Promise<{ message?: string } | void>) => void }) {
    const [list, setList] = useState("");
    const [plan, setPlan] = useState<Plan | null>(null);
    const [taken, setTaken] = useState<number[]>([]);

    return (
        <div>
            <label htmlFor="list" className="text-sm text-zinc-400 mb-3 block">
                One part per line, with a colour if it matters, and how many. You get the fewest boxes to open.
            </label>
            <textarea id="list" rows={3} value={list} onChange={(e) => setList(e.target.value)} placeholder={"3001 red x4\n3020"} className={`${field} w-full font-mono mb-3`} />
            <button
                className={primary}
                onClick={() => act(async () => {
                    setPlan(await call('/inventory/plan', 'POST', { parts: parseList(list) }));
                    setTaken([]);
                })}
            >
                Find Boxes
            </button>
            {plan && (
                <ol className="mt-4 space-y-2 text-sm">
                    {plan.boxes.map((step) => {
                        const ids = step.items.map((i) => i.id);
                        const gone = taken.includes(ids[0]);
                        return (
                            <li key={step.box} className="flex justify-between items-center gap-3 border-t border-zinc-800 pt-2">
                                <span className={gone ? 'text-zinc-500 line-through' : ''}>
                                    <b>Box {step.box}:</b> {contents(step.items)}
                                    {step.items.some((i) => i.unsure) && <span className="text-amber-300"> (some unsure)</span>}
                                </span>
                                <button
                                    className={quiet}
                                    onClick={() => act(async () => {
                                        await call(gone ? '/inventory/put_back' : '/inventory/remove', 'POST', { items: ids });
                                        setTaken(gone ? taken.filter((i) => !ids.includes(i)) : [...taken, ...ids]);
                                    })}
                                >
                                    {gone ? 'Undo' : 'Taken'}
                                </button>
                            </li>
                        );
                    })}
                    {Object.entries(plan.missing).map(([part, n]) => (
                        <li key={part} className="text-amber-300 border-t border-zinc-800 pt-2">Not in stock: {n} × {part}</li>
                    ))}
                    {plan.boxes.length > 0 && (
                        <li className="text-zinc-400 border-t border-zinc-800 pt-2">
                            {plan.boxes.length} {plan.boxes.length === 1 ? 'box' : 'boxes'} to open
                        </li>
                    )}
                </ol>
            )}
        </div>
    );
}
