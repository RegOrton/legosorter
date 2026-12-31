"use client";
import { useCallback, useEffect, useState } from 'react';
import { API_URL, call, count, field, label, primary, quiet, type Item } from './api';
import { SCANNER_PAUSE } from './BoxAlert';

/** One doubtful brick after another, with the likeliest names to choose from. */
export function CheckBricks({ act }: { act: (action: () => Promise<{ message?: string } | void>) => Promise<void> }) {
    const [items, setItems] = useState<Item[] | null>(null);
    const [skipped, setSkipped] = useState<number[]>([]);
    const [last, setLast] = useState<{ item: Item; removed: boolean } | null>(null);
    const [typed, setTyped] = useState("");

    const load = useCallback(async () => {
        try {
            setItems((await call('/inventory/items?unsure=true&limit=1000')).items);
        } catch {
            setItems(null);
        }
    }, []);
    useEffect(() => {
        const first = setTimeout(load, 0);
        const timer = setInterval(load, 3000);
        return () => {
            clearTimeout(first);
            clearInterval(timer);
        };
    }, [load]);

    const waiting = items?.filter((i) => !skipped.includes(i.id)) ?? [];
    const item = waiting[0];

    const settle = (path: string, body: unknown, removed = false) => act(async () => {
        if (!item) return;
        await call(path, 'POST', body);
        setItems((all) => all?.filter((i) => i.id !== item.id) ?? null);
        setLast({ item, removed });
        setTyped("");
    });
    const name = (part: string, color?: string) => settle(`/inventory/items/${item.id}/correct`, { part, color });

    // The sorter's own guesses first, then what the part finder adds
    const guesses = item ? [
        ...(item.part === "Unknown" ? [] : [{ part: item.part, name: item.name, image: null as string | null }]),
        ...item.alternatives.map((part) => ({ part, name: null as string | null, image: null as string | null })),
        ...(item.suggestions ?? []),
    ].reduce<{ part: string; name: string | null; image: string | null }[]>((list, g) => {
        const same = list.find((l) => l.part === g.part);
        if (same) {
            same.image ??= g.image;
            same.name ??= g.name;
            return list;
        }
        return [...list, { ...g }];
    }, []).slice(0, 9) : [];

    useEffect(() => {
        let timer: ReturnType<typeof setTimeout> | undefined;
        const press = (e: KeyboardEvent) => {
            clearTimeout(timer);
            if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement || e.ctrlKey || e.metaKey || e.altKey) return;
            const guess = guesses[Number(e.key) - 1];
            // A barcode scanner types too, but much faster. Only a key that no other follows at once is an answer
            if (guess && !e.repeat) timer = setTimeout(() => name(guess.part), SCANNER_PAUSE);
            else if (e.key === "s" && item) setSkipped([...skipped, item.id]);
        };
        window.addEventListener("keydown", press);
        return () => window.removeEventListener("keydown", press); // the timer goes on: a new picture of the page is no reason to drop an answer
    });

    if (!items) return <p className="text-zinc-400">Loading</p>;
    return (
        <div className="space-y-6">
            {last && (
                <div className="flex items-center justify-between gap-4 text-sm bg-zinc-950 rounded-lg px-4 py-2">
                    <span className="text-zinc-300">{last.removed ? 'Removed from the records' : 'Saved'}</span>
                    <button
                        className={quiet}
                        onClick={() => act(async () => {
                            await (last.removed ? call('/inventory/put_back', 'POST', { items: [last.item.id] })
                                : call(`/inventory/items/${last.item.id}/reopen`, 'POST'));
                            setLast(null);
                            load();
                        })}
                    >
                        Undo
                    </button>
                </div>
            )}
            {!item ? (
                <div className="py-8 text-center">
                    <p className="text-lg font-bold">{skipped.length && items.length ? `${count(items.length, 'brick')} skipped` : 'All bricks are checked'}</p>
                    {skipped.length > 0 && items.length > 0 && <button className={`${quiet} mt-4`} onClick={() => setSkipped([])}>Show them again</button>}
                </div>
            ) : (
                <div className="grid grid-cols-1 md:grid-cols-[minmax(0,20rem)_minmax(0,1fr)] gap-6">
                    <div>
                        {item.has_image
                            ? <img src={`${API_URL}/inventory/items/${item.id}/image`} alt="The brick to check" className="w-full aspect-square object-cover rounded-lg" />
                            : <div className="w-full aspect-square rounded-lg bg-zinc-950 flex items-center justify-center text-zinc-500">No picture</div>}
                        <p className="text-sm text-zinc-400 mt-3">
                            {item.color ?? 'Colour not known'}, in box {item.box}. {count(waiting.length, 'brick')} left.
                        </p>
                    </div>
                    <div>
                        <h3 className="font-bold text-lg mb-1">Which part is this?</h3>
                        <p className="text-sm text-zinc-400 mb-4">Click it, or press its number. S skips.</p>
                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                            {guesses.map((g, i) => (
                                <button key={g.part} onClick={() => name(g.part)} className="flex items-center gap-3 text-left bg-zinc-950 hover:bg-zinc-800 border border-zinc-800 rounded-lg p-2 min-h-16">
                                    <span className="w-6 text-center text-sm text-zinc-400 shrink-0">{i + 1}</span>
                                    {g.image && <img src={g.image} alt="" className="w-14 h-14 rounded shrink-0" />}
                                    <span className="min-w-0">
                                        <b className="font-mono">{g.part}</b>
                                        {g.name && <span className="block text-sm text-zinc-400 line-clamp-2">{g.name}</span>}
                                    </span>
                                </button>
                            ))}
                        </div>
                        <form
                            className="flex flex-wrap gap-2 mt-4"
                            onSubmit={(e) => {
                                e.preventDefault();
                                const [part, ...color] = typed.trim().split(/\s+/);
                                if (part) name(part, color.join(" ") || undefined);
                            }}
                        >
                            <label htmlFor="other-part" className="sr-only">Another part number, with its colour if that is wrong too</label>
                            <input id="other-part" value={typed} onChange={(e) => setTyped(e.target.value)} placeholder="Another number, such as 3001 red" className={`${field} flex-1 min-w-56`} />
                            <button className={primary} disabled={!typed.trim()}>Save</button>
                        </form>
                        <div className="flex gap-2 mt-4">
                            <button className={quiet} onClick={() => setSkipped([...skipped, item.id])}>Skip</button>
                            <button className={quiet} title={label(item)} onClick={() => settle('/inventory/remove', { items: [item.id] }, true)}>Not a brick</button>
                        </div>
                    </div>
                </div>
            )}
        </div>
    );
}
