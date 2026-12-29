"use client";
import { useRef, useState } from 'react';
import { API_URL, call, primary, quiet } from './api';

const SIDES = ["Left", "Top", "Right", "Bottom"];
const SMALLEST = 0.1; // of the picture that must remain

/** The live picture. While editing, four lines can be dragged onto the edges of the belt. */
export function BeltEdges({ region, editing, done, act }: {
    region: number[];
    editing: boolean;
    done: () => void;
    act: (action: () => Promise<{ message?: string } | void>) => Promise<void>;
}) {
    const box = useRef<HTMLDivElement>(null);
    const [draft, setDraft] = useState<number[] | null>(null);
    const [left, top, right, bottom] = draft ?? region;

    const move = (side: number, to: number) => setDraft((old) => {
        const next = [...(old ?? region)];
        const low = side < 2 ? 0 : next[side - 2] + SMALLEST;
        const high = side < 2 ? next[side + 2] - SMALLEST : 1;
        next[side] = Math.min(Math.max(to, low), high);
        return next;
    });
    const drag = (side: number) => (e: React.PointerEvent) => {
        if (!e.currentTarget.hasPointerCapture(e.pointerId) || !box.current) return;
        const r = box.current.getBoundingClientRect();
        move(side, side % 2 ? (e.clientY - r.top) / r.height : (e.clientX - r.left) / r.width);
    };
    const press = (side: number) => (e: React.KeyboardEvent) => {
        const by = { ArrowLeft: -1, ArrowUp: -1, ArrowRight: 1, ArrowDown: 1 }[e.key];
        if (!by) return;
        e.preventDefault();
        move(side, [left, top, right, bottom][side] + by * 0.005);
    };
    const percent = (v: number) => `${v * 100}%`;
    const close = () => {
        setDraft(null);
        done();
    };

    return (
        <div>
            <div ref={box} className="relative select-none">
                {/* eslint-disable-next-line @next/next/no-img-element -- a live stream */}
                <img src={`${API_URL}/video/stream`} alt="What the camera sees" draggable={false} className="w-full rounded-lg border border-zinc-800 bg-zinc-950" />
                {editing && (
                    <>
                        <div
                            className="absolute inset-0 bg-black/60 pointer-events-none rounded-lg"
                            style={{ clipPath: `polygon(evenodd, 0 0, 100% 0, 100% 100%, 0 100%, 0 0, ${percent(left)} ${percent(top)}, ${percent(right)} ${percent(top)}, ${percent(right)} ${percent(bottom)}, ${percent(left)} ${percent(bottom)}, ${percent(left)} ${percent(top)})` }}
                        />
                        {[left, top, right, bottom].map((value, side) => (
                            <div
                                key={SIDES[side]}
                                role="slider"
                                tabIndex={0}
                                aria-label={`${SIDES[side]} edge of the belt`}
                                aria-orientation={side % 2 ? "vertical" : "horizontal"}
                                aria-valuemin={0}
                                aria-valuemax={100}
                                aria-valuenow={Math.round(value * 100)}
                                onPointerDown={(e) => e.currentTarget.setPointerCapture(e.pointerId)}
                                onPointerMove={drag(side)}
                                onKeyDown={press(side)}
                                className={`absolute touch-none flex items-center justify-center group outline-none ${side % 2 ? 'h-8 -translate-y-1/2 cursor-ns-resize' : 'w-8 -translate-x-1/2 cursor-ew-resize'}`}
                                style={side % 2
                                    ? { top: percent(value), left: percent(left), width: percent(right - left) }
                                    : { left: percent(value), top: percent(top), height: percent(bottom - top) }}
                            >
                                <span className={`absolute bg-blue-400 group-focus-visible:bg-amber-300 ${side % 2 ? 'h-0.5 w-full' : 'w-0.5 h-full'}`} />
                                <span className={`relative rounded-full bg-blue-400 group-focus-visible:bg-amber-300 border-2 border-white ${side % 2 ? 'w-10 h-4' : 'w-4 h-10'}`} />
                            </div>
                        ))}
                    </>
                )}
            </div>
            {editing && (
                <div className="flex flex-wrap items-center gap-3 mt-3">
                    <p className="text-sm text-zinc-300 basis-full">
                        Drag the blue lines onto the edges of the belt. Leave them at the border where the belt fills the picture.
                    </p>
                    <button
                        className={primary}
                        onClick={() => act(async () => {
                            const chosen = [left, top, right, bottom].map((v) => v.toFixed(4)).join(",");
                            await call(`/inference/detector/params?belt_region=${chosen}`, 'POST');
                            close();
                            return { message: "The edges of the belt are saved" };
                        })}
                    >
                        Save the edges
                    </button>
                    <button className={quiet} onClick={close}>Cancel</button>
                </div>
            )}
        </div>
    );
}
