export const API_URL = "http://localhost:8000";

export type Suggestion = { part: string; name: string; image: string };
export type Item = { id: number; box: number; part: string; name: string | null; color: string | null; unsure: number; confidence: number; alternatives: string[]; has_image: number; suggestions: Suggestion[] | null };
export type Box = { id: number; count: number; capacity: number; status: string };
export type Plan = { boxes: { box: number; items: Item[] }[]; missing: Record<string, number> };
export type Sorting = {
    active: boolean;
    added: number;
    checked: number;
    box_changes: { full: number; next: number }[];
    current_box: Box | null;
    recent: Item[];
    finder: { waiting: number; asked: number; message: string | null };
    error: string | null;
};
export type StepState = "done" | "todo" | "recommended" | "optional" | "running" | "blocked";
export type Step = { id: string; state: StepState; detail: string };
export type Workflow = {
    stages: { id: string; steps: Step[] }[];
    next: { stage: string; step: string } | null;
    belt_region: number[]; // left, top, right, bottom as shares of the picture
    running: boolean;
    error: string | null;
};

/** Calls the vision service. Throws an Error with a message for the user. */
export async function call(path: string, method = 'GET', body?: unknown) {
    let res: Response;
    try {
        res = await fetch(`${API_URL}${path}`, {
            method,
            headers: body ? { 'Content-Type': 'application/json' } : undefined,
            body: body ? JSON.stringify(body) : undefined,
        });
    } catch {
        throw new Error("The vision service does not answer. Is it running?");
    }
    const data = await res.json();
    if (!res.ok) throw new Error(typeof data.detail === 'string' ? data.detail : "The request was not understood");
    return data;
}

/** "3001 Red", or the number alone if the colour is not known. */
export const label = (i: { part: string; color: string | null }) => i.color ? `${i.part} ${i.color}` : i.part;

export const count = (n: number, thing: string) => `${n} ${thing}${n === 1 ? '' : 's'}`;

export const quiet = "bg-zinc-800 hover:bg-zinc-700 text-zinc-200 px-3 py-1.5 rounded text-xs font-bold disabled:opacity-50";
export const primary = "bg-blue-600 hover:bg-blue-500 text-white px-4 py-2.5 rounded-lg text-sm font-bold disabled:opacity-50";
export const field = "bg-zinc-950 border border-zinc-700 rounded px-3 py-2 text-sm text-zinc-200";
