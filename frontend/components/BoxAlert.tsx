"use client";
import { useCallback, useEffect, useRef, useState } from 'react';
import { API_URL, call, field, quiet, type Sorting } from './api';

/** A barcode scanner types like a keyboard, with less than this many milliseconds between keys. */
export const SCANNER_PAUSE = 100;
const REMIND_AFTER = 15000;

let audio: AudioContext | null = null;

/** Browsers only allow sound after a click or a key. */
function wakeAudio() {
    try {
        audio ??= new AudioContext();
        if (audio.state === "suspended") audio.resume().catch(() => {});
    } catch {
        audio = null; // no sound on this computer
    }
}

function play(...notes: number[]) {
    if (audio?.state !== "running") return;
    notes.forEach((pitch, i) => {
        const start = audio!.currentTime + i * 0.22, tone = audio!.createOscillator(), volume = audio!.createGain();
        tone.frequency.value = pitch;
        volume.gain.setValueAtTime(0.35, start);
        volume.gain.exponentialRampToValueAtTime(0.001, start + 0.2);
        tone.connect(volume).connect(audio!.destination);
        tone.start(start);
        tone.stop(start + 0.2);
    });
}
const chime = () => play(880, 1175, 880, 1175);

/** Must follow a click. Does nothing if the person has answered before. */
export function askToNotify() {
    if ('Notification' in window && Notification.permission === "default") Notification.requestPermission();
}

function notify(title: string, body: string) {
    if (!('Notification' in window) || Notification.permission !== "granted") return null;
    try {
        const note = new Notification(title, { body, tag: "box", requireInteraction: true });
        note.onclick = () => window.focus();
        return note;
    } catch {
        return null; // phones do not allow it from a page
    }
}

/** Calls back every second, also in a hidden tab, where browsers slow down ordinary timers to once a minute. */
function everySecond(callback: () => void) {
    const url = URL.createObjectURL(new Blob(["setInterval(() => postMessage(0), 1000)"], { type: "text/javascript" }));
    const worker = new Worker(url);
    worker.onmessage = callback;
    return () => {
        worker.terminate();
        URL.revokeObjectURL(url);
    };
}

/** On every page: says when a box is full until another one is there, and listens for the barcodes on the boxes. */
export function BoxAlert() {
    const [sorting, setSorting] = useState<Sorting | null>(null);
    const [message, setMessage] = useState<{ text: string; bad: boolean } | null>(null);
    const busy = useRef(false);

    const load = useCallback(async () => {
        if (busy.current) return;
        busy.current = true;
        try {
            setSorting(await call('/sorting/status'));
        } catch {
            // The header says that the service is offline. A full box stays full
        }
        busy.current = false;
    }, []);
    const change = useCallback(async (path: string, body: unknown) => {
        try {
            setMessage({ text: (await call(path, 'POST', body)).message, bad: false });
            play(1320);
        } catch (e) {
            setMessage({ text: e instanceof Error ? e.message : "That did not work", bad: true });
            play(220, 220);
        }
        load();
    }, [load]);

    useEffect(() => everySecond(load), [load]);
    useEffect(() => {
        if (!message) return;
        const timer = setTimeout(() => setMessage(null), 6000);
        return () => clearTimeout(timer);
    }, [message]);

    const box = sorting?.box_full ? sorting.current_box : null;
    const full = box?.id, next = sorting?.next_box, active = sorting?.active;
    useEffect(() => {
        if (!full || !active) return;
        chime();
        const reminder = setInterval(chime, REMIND_AFTER);
        const note = notify(`Box ${full} is full`, `Put box ${next} under the belt, then scan it or press "Box changed".`);
        return () => {
            clearInterval(reminder);
            note?.close();
        };
    }, [full, next, active]);

    useEffect(() => {
        let typed = "", last = 0, timer: ReturnType<typeof setTimeout> | undefined;
        const finish = () => {
            const code = typed;
            typed = "";
            clearTimeout(timer);
            if (code.length >= 6) change('/inventory/boxes/scan', { code });
            return code.length >= 6;
        };
        const press = (e: KeyboardEvent) => {
            wakeAudio();
            const now = performance.now();
            if (now - last > SCANNER_PAUSE) typed = "";
            last = now;
            if (/^\d$/.test(e.key) && !e.repeat) {
                typed += e.key;
                clearTimeout(timer);
                timer = setTimeout(finish, SCANNER_PAUSE); // some scanners send nothing after the code
            } else if ((e.key === "Enter" || e.key === "Tab") && finish()) {
                e.preventDefault(); // or it would press the button that was used last, such as "Stop sorting"
                e.stopPropagation();
            }
        };
        window.addEventListener("keydown", press, true);
        window.addEventListener("pointerdown", wakeAudio, true);
        return () => {
            clearTimeout(timer);
            window.removeEventListener("keydown", press, true);
            window.removeEventListener("pointerdown", wakeAudio, true);
        };
    }, [change]);

    return (
        <div className="sticky bottom-0 z-50 mt-auto text-zinc-50">
            <div role="status">
                {message && <p className={`px-4 sm:px-6 py-3 font-bold ${message.bad ? 'bg-red-800' : 'bg-emerald-800'}`}>{message.text}</p>}
            </div>
            <div role="alert">
                {box && (
                    <div className="bg-amber-400 text-zinc-950 px-4 sm:px-6 py-4 flex flex-wrap items-center justify-between gap-x-6 gap-y-3">
                        <div>
                            <p className="text-xl font-bold">Box {box.id} is full. Put box {next} under the belt.</p>
                            <p className="text-sm mt-1">
                                {active ? `Until you say so, bricks are still recorded in box ${box.id} (${box.count} of ${box.capacity}). Change it while no brick is on its way.` : 'Then scan its label, or press the button.'}
                            </p>
                        </div>
                        <button className="bg-zinc-950 text-white px-6 py-3 rounded-lg font-bold" onClick={() => change('/inventory/boxes/change', { box: next })}>Box changed</button>
                    </div>
                )}
            </div>
        </div>
    );
}

/** Printing barcodes for the boxes, and trying out the alert. */
export function BoxLabels() {
    const [first, setFirst] = useState("1");
    const [many, setMany] = useState("10");
    const [heard, setHeard] = useState("");
    const right = Number(first) >= 1 && Number(many) >= 1 && Number(many) <= 200;
    return (
        <div className="border-t border-zinc-800 pt-5 space-y-3 text-sm">
            <h3 className="font-bold text-base">Barcodes for the boxes</h3>
            <p className="text-zinc-400">Print a label for each box. Scan it with a USB barcode scanner when the box stands under the belt, while this app is the window in front.</p>
            <div className="flex flex-wrap items-center gap-2">
                <label htmlFor="labels-count">Print</label>
                <input id="labels-count" type="number" min={1} max={200} value={many} onChange={(e) => setMany(e.target.value)} className={`${field} w-20`} />
                <label htmlFor="labels-first">labels from box</label>
                <input id="labels-first" type="number" min={1} value={first} onChange={(e) => setFirst(e.target.value)} className={`${field} w-24`} />
                {right && <a className={quiet} href={`${API_URL}/inventory/boxes/labels?first=${first}&count=${many}`} target="_blank" rel="noreferrer">Open labels</a>}
            </div>
            <div className="flex flex-wrap items-center gap-3">
                <button
                    className={quiet}
                    onClick={async () => {
                        wakeAudio();
                        if ('Notification' in window && Notification.permission === "default") await Notification.requestPermission();
                        chime();
                        notify("Test", "This is how you hear about a full box.");
                        setHeard('Notification' in window && Notification.permission === "granted" ? "You should hear four notes and see a notification" : "You should hear four notes. Notifications are blocked in this browser");
                    }}
                >
                    Test the full-box alert
                </button>
                <span role="status" className="text-zinc-300">{heard}</span>
            </div>
        </div>
    );
}
