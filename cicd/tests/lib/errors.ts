/** What went wrong, as text for a log line or a report (#702): an Error's message, or the thrown value. */
export const errorText = (e: unknown): string => (e instanceof Error ? e.message : String(e));
