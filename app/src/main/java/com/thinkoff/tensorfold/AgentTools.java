package com.thinkoff.tensorfold;

import android.app.Activity;
import android.content.ActivityNotFoundException;
import android.content.Intent;
import android.net.Uri;
import android.provider.AlarmClock;
import android.provider.CalendarContract;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.text.ParseException;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * The assistant's tools, kept light: the phone prefills the tool text at about 6 tok/s, so every token of it is
 * waiting time on the first reply of a chat. The list is written in one compact block instead of the chat template's
 * JSON schemas, with one example call in the template's own format. Measured on the Mac (10 Dec 2026, 12 questions):
 * this wording made 7 of 8 tool requests clean calls and answered all 4 plain questions without a tool; a list with
 * NAME placeholders made 4 of 8; the template's JSON schemas, shortened, cost 372 tokens and did worse.
 *
 * Nothing runs silently. A timer, alarm, event or message opens the phone's own app with the fields filled in, and
 * the user confirms there. Notes stay in a file in the app's own folder.
 */
final class AgentTools {
    private AgentTools() {}

    static final String PREF = "agent_tools";

    /** Appended to the system text. Its wording is what was tried on the Mac; change it only with a new test run. */
    static String systemBlock(Date now) {
        return systemBlock(now, false);
    }

    static String systemBlock(Date now, boolean webToolsOn) {
        return systemBlock(now, webToolsOn, false);
    }

    static String systemBlock(Date now, boolean webToolsOn, boolean libraryOn) {
        SimpleDateFormat day = new SimpleDateFormat("EEEE yyyy-MM-dd", Locale.US);
        SimpleDateFormat time = new SimpleDateFormat("HH:mm", Locale.US);
        String base = "Today is " + day.format(now) + ", the time is " + time.format(now) + ". "
                + "Use a tool only when the request needs one.\n"
                + "To use a tool, reply only with a call like this:\n"
                + "<tool_call>\n<function=set_timer>\n<parameter=minutes>\n10\n</parameter>\n</function>\n</tool_call>\n"
                + "Tools and their parameters:\n"
                + "set_timer: minutes\n"
                + "set_alarm: time (HH:MM)\n"
                + "add_event: title, start (YYYY-MM-DD HH:MM), minutes (optional)\n"
                + "send_message: to, text (the user taps Send)\n"
                + "save_note: text (a fact to remember)\n"
                + "search_notes: query";
        if (libraryOn) {
            base += "\nsearch_library: query (searches your indexed local documents and PDFs)";
        }
        if (webToolsOn) {
            base += "\nweb_search: query"
                    + "\nfetch_page: url (one of the search results, or a URL the user gave)";
        }
        return base;
    }

    static final class Call {
        final String name;
        final Map<String, String> args;

        Call(String name, Map<String, String> args) {
            this.name = name;
            this.args = args;
        }

        JSONObject toJson() throws JSONException {
            JSONObject a = new JSONObject();
            for (Map.Entry<String, String> e : args.entrySet()) a.put(e.getKey(), e.getValue());
            return new JSONObject().put("type", "function")
                    .put("function", new JSONObject().put("name", name).put("arguments", a));
        }
    }

    static final class Parsed {
        final String text;
        final List<Call> calls;

        Parsed(String text, List<Call> calls) {
            this.text = text;
            this.calls = calls;
        }
    }

    // The engine leaves out special tokens when it turns ids into text, and <tool_call> is one, so a call reaches
    // the app as the bare <function=...> block. Both spellings are accepted, and so is "function=NAME>" without its
    // "<": with this short tool text the model wrote that in 3 of 12 test replies, the rest of the block intact.
    private static final Pattern BLOCK = Pattern.compile(
            "(?:<tool_call>\\s*)?<?function=([A-Za-z_]+)>(.*?)</function>(?:\\s*</tool(?:_call)?>)?", Pattern.DOTALL);
    private static final Pattern CALL_START = Pattern.compile("<tool_call>|<?function=[A-Za-z_]+>");
    // Also takes <parameter name="url"> and a missing </parameter> before the next tag; names are lower-cased, since
    // the model sometimes writes URL for url (26 Dec: three fetch_page calls refused as "URL is empty" in one turn).
    private static final Pattern PARAM = Pattern.compile(
            "<parameter(?:=|\\s+name=)\"?([A-Za-z_]+)\"?\\s*>\\s*(.*?)\\s*(?:</parameter>|(?=<parameter[=\\s])|$)", Pattern.DOTALL);
    private static final Pattern BARE_URL = Pattern.compile("https?://[^\\s<>\"'`]+");

    /**
     * Only the calls that end the reply run: a call followed by more prose is an example the model is explaining, and
     * a call inside a ``` or ~~~ code block is a quoted sample. Both stay in the text.
     */
    static Parsed parse(String reply) {
        List<int[]> spans = new ArrayList<>();
        List<Call> found = new ArrayList<>();
        Matcher m = BLOCK.matcher(reply);
        while (m.find()) {
            if (quotedExample(reply, m.start())) continue;
            Map<String, String> args = new LinkedHashMap<>();
            Matcher p = PARAM.matcher(m.group(2));
            while (p.find()) args.putIfAbsent(p.group(1).toLowerCase(java.util.Locale.ROOT), p.group(2).trim());
            fillMissingArgs(m.group(1), m.group(2), args);
            spans.add(new int[]{m.start(), m.end()});
            found.add(new Call(m.group(1), args));
        }
        // Walk back from the end: a call counts while only whitespace (or a closing tag) follows it.
        int first = spans.size();
        int tail = reply.length();
        for (int k = spans.size() - 1; k >= 0; k--) {
            String after = reply.substring(spans.get(k)[1], tail).replace("</tool_call>", "").replace("<tool_call>", "");
            if (!after.trim().isEmpty()) break;
            first = k;
            tail = spans.get(k)[0];
        }
        List<Call> calls = new ArrayList<>(found.subList(first, found.size()));
        String text = first < spans.size() ? reply.substring(0, spans.get(first)[0]) : reply;
        return new Parsed(text.replace("<tool_call>", "").replace("</tool_call>", "").trim(), calls);
    }

    /** Common other names for a tool's one argument, and a bare URL in the call, fill a missing url or query. */
    static void fillMissingArgs(String tool, String body, Map<String, String> args) {
        if ("fetch_page".equals(tool) && args.getOrDefault("url", "").isEmpty()) {
            for (String alt : new String[]{"link", "href", "page", "uri", "address", "source"}) {
                String v = args.get(alt);
                if (v != null && !v.isEmpty()) { args.put("url", v); return; }
            }
            Matcher u = BARE_URL.matcher(body);
            if (u.find()) args.put("url", u.group().replaceAll("[).,;\\]]+$", ""));
        } else if ("web_search".equals(tool) && args.getOrDefault("query", "").isEmpty()) {
            for (String alt : new String[]{"q", "search", "search_query", "text", "terms"}) {
                String v = args.get(alt);
                if (v != null && !v.isEmpty()) { args.put("query", v); return; }
            }
        }
    }

    private static final Pattern EXAMPLE_LEAD = Pattern.compile(
            "(?i)(for example|for instance|e\\.g\\.|an example|example|like this|such as|looks like|look like|the format is|the syntax is)\\s*:?\\s*$");

    /**
     * True when the call at {@code at} is quoted rather than made: inside a code block, after unfinished prose or an
     * inline `code` mark on its own line, or right after "for example:" or the like.
     */
    static boolean quotedExample(String s, int at) {
        if (insideFence(s, at)) return true;
        int lineStart = s.lastIndexOf('\n', at - 1) + 1;
        // Text before it on its line makes it an example, unless that text is a finished sentence ("Sure! " then the
        // call, when the engine dropped the <tool_call> line break). An inline `code` mark always quotes.
        String lead = s.substring(lineStart, at).trim();
        if (!lead.isEmpty() && (lead.contains("`") || !(lead.endsWith(".") || lead.endsWith("!") || lead.endsWith("?")))) {
            return true;
        }
        String before = s.substring(0, lineStart).replace("<tool_call>", "").replace("</tool_call>", "").trim();
        return EXAMPLE_LEAD.matcher(before).find();
    }

    /** True when {@code at} lies inside a ``` or ~~~ code block: an odd number of that fence opens before it. */
    static boolean insideFence(String s, int at) {
        for (String f : new String[]{"```", "~~~"}) {
            int n = 0;
            for (int i = s.indexOf(f); i >= 0 && i < at; i = s.indexOf(f, i + 3)) n++;
            if (n % 2 == 1) return true;
        }
        return false;
    }

    /** What to show (and speak) while a reply streams: everything before a call starts. */
    static String visible(String partial) {
        int cut = partial.length();
        Matcher m = CALL_START.matcher(partial);
        while (m.find()) {
            if (!insideFence(partial, m.start())) { cut = m.start(); break; }
        }
        // A half-written mark at the very end ("<func", "function=set_ti") is not shown either.
        if (!insideFence(partial, partial.length())) for (String mark : new String[]{"<tool_call>", "<function=", "function="}) {
            for (int len = Math.min(mark.length() + 24, partial.length()); len > 0; len--) {
                String tail = partial.substring(partial.length() - len);
                boolean partialMark = mark.startsWith(tail)
                        || (tail.startsWith(mark) && tail.substring(mark.length()).matches("[A-Za-z_]*"));
                if (partialMark) {
                    cut = Math.min(cut, partial.length() - len);
                    break;
                }
            }
        }
        return partial.substring(0, cut).trim();
    }

    /**
     * A reply that says something was set, saved or sent although no tool ran. The model does this now and then
     * ("I've saved your bike lock code", seen in the 10 Dec Mac test), so nothing counts as done unless a tool ran.
     * The patterns are the iPhone app's, English only.
     */
    private static final Pattern[] CLAIMS = {
            Pattern.compile("\\b(i've|i have|i just)\\s+(also\\s+|now\\s+)?(set|saved|noted|scheduled|started|added|created|jotted|recorded|stored|sent|texted|messaged)\\b", Pattern.CASE_INSENSITIVE),
            Pattern.compile("\\b(timer|reminder|note|alarm|event|message|text)\\b[^.!?]{0,40}\\b(is set|set for|started|saved|scheduled|has been (set|saved|added|created|scheduled|noted|sent))", Pattern.CASE_INSENSITIVE),
            Pattern.compile("\\bhas been (saved|set|added|noted|scheduled|created|sent)\\b", Pattern.CASE_INSENSITIVE),
    };

    static boolean claimsAction(String text) {
        for (Pattern p : CLAIMS) if (p.matcher(text).find()) return true;
        return false;
    }

    /** Sent as a user turn, unseen, after such a reply. On the iPhone the model then made the call it had claimed. */
    static final String NUDGE = "[App] No tool was called, so nothing has been done yet. Call the tool now for what you just said you did.";

    /** One visible tool step (e.g. "Searched: query · 5 results" or "Read: example.com") with expandable detail. */
    static final class Step {
        final String summary;
        final String detail;

        Step(String summary, String detail) {
            this.summary = summary == null ? "" : summary;
            this.detail = detail == null ? "" : detail;
        }

        JSONObject toJson() throws JSONException {
            return new JSONObject()
                    .put("summary", summary)
                    .put("detail", detail);
        }

        static Step fromJson(JSONObject o) {
            if (o == null) return null;
            String s = o.optString("summary", "").trim();
            if (s.isEmpty()) return null;
            return new Step(s, o.optString("detail", ""));
        }

        static JSONArray listToJson(List<Step> steps) {
            JSONArray arr = new JSONArray();
            if (steps == null) return arr;
            for (Step st : steps) {
                if (st == null || st.summary.isEmpty()) continue;
                try { arr.put(st.toJson()); } catch (JSONException ignored) {}
            }
            return arr;
        }

        static List<Step> listFromJson(JSONArray arr) {
            List<Step> out = new ArrayList<>();
            if (arr == null) return out;
            for (int i = 0; i < arr.length(); i++) {
                Step st = fromJson(arr.optJSONObject(i));
                if (st != null) out.add(st);
            }
            return out;
        }
    }

    static final class Result {
        /** The tool message the model reads. */
        final String forModel;
        /** The line the user sees under the reply. */
        final String shown;
        /** The model must read the result and answer (a lookup). */
        final boolean answer;
        /** Optional structured lookup steps (collapsed in UI, expandable to the snippets/text the model saw). */
        final List<Step> steps;

        Result(String forModel, String shown, boolean answer) {
            this(forModel, shown, answer, java.util.Collections.emptyList());
        }

        Result(String forModel, String shown, boolean answer, List<Step> steps) {
            this.forModel = forModel;
            this.shown = shown;
            this.answer = answer;
            this.steps = steps == null ? java.util.Collections.emptyList()
                    : java.util.Collections.unmodifiableList(new ArrayList<>(steps));
        }

        static Result refused(String why) {
            return new Result("Not done: " + why + ".", "⚠️ Not done: " + why, false);
        }
    }

    interface ConfirmHost {
        /** Blocks off-UI thread until user taps Allow or Cancel in a dialog showing exact tool args. */
        boolean confirmToolDialog(Call c, String summary);
        /** Blocks off-UI thread until user taps Send or Skip on status bar (60 s timeout -> false). */
        boolean confirmFollowUpSearch(String query);
    }

    static String describeCallForConfirm(Call c) {
        return describeCallForConfirm(c, null);
    }

    static String describeCallForConfirm(Call c, WebSecurity.TurnGuard guard) {
        StringBuilder sb = new StringBuilder();
        String origin = (guard != null && !guard.isWebTainted() && guard.isLocalTainted())
                ? "A local library document was read in this turn."
                : "Untrusted external content was read in this turn.";
        sb.append(origin).append(" Confirm before running ").append(c.name).append(":\n");
        for (Map.Entry<String, String> e : c.args.entrySet()) {
            sb.append("\n").append(e.getKey()).append(": ").append(e.getValue());
        }
        return sb.toString();
    }

    static Result run(Activity a, Call c) {
        return run(a, c, false, null, null, null);
    }

    /**
     * Runs one tool call, enforcing {@link WebSecurity.TurnGuard} taint, URL allow-list,
     * and confirmation dialogs/prompts. Must be called off the UI thread when web tools or confirmations may run.
     */
    static Result run(Activity a, Call c, boolean webToolsOn, WebSecurity.TurnGuard guard,
                      WebTools.StatusSink status, ConfirmHost confirm) {
        try {
            if (guard != null) {
                WebSecurity.PolicyCheck policy = guard.checkToolPolicy(c);
                if (policy.decision == WebSecurity.Decision.REFUSE) {
                    boolean shouldAnswer = "search_notes".equals(c.name) || "search_library".equals(c.name)
                            || "fetch_page".equals(c.name) || "web_search".equals(c.name);
                    String forModel = policy.reason + ".";
                    if ("fetch_page".equals(c.name) && c.args.getOrDefault("url", "").trim().isEmpty()) {
                        forModel = "URL is empty: write the call as <parameter=url>https://...</parameter>"
                                + " with one URL from the search results, or answer from the results you have.";
                    }
                    return new Result(forModel, "⚠️ Blocked: " + policy.reason, shouldAnswer);
                }
                if (policy.decision == WebSecurity.Decision.NEEDS_SEARCH_CONFIRM) {
                    String q = arg(c, "query");
                    if (q.isEmpty()) return Result.refused("the search query is empty");
                    boolean ok = confirm != null && confirm.confirmFollowUpSearch(q);
                    if (!ok) {
                        return new Result("The user declined the web search.", "🔎 Search declined: " + q, true);
                    }
                } else if (policy.decision == WebSecurity.Decision.NEEDS_CONFIRM_DIALOG) {
                    boolean ok = confirm != null && confirm.confirmToolDialog(c, describeCallForConfirm(c, guard));
                    if (!ok) {
                        return new Result("The user declined " + c.name + ".", "⚠️ Declined: " + c.name, false);
                    }
                }
            }
            switch (c.name) {
                case "web_search":
                    if (!webToolsOn) return Result.refused("web lookups are turned off in Settings");
                    return WebTools.runSearch(a, arg(c, "query"), guard != null ? guard : new WebSecurity.TurnGuard(), status);
                case "fetch_page":
                    if (!webToolsOn) return Result.refused("web lookups are turned off in Settings");
                    return WebTools.runFetch(a, arg(c, "url"), guard != null ? guard : new WebSecurity.TurnGuard(), status);
                case "set_timer": return timer(a, c);
                case "set_alarm": return alarm(a, c);
                case "add_event": return event(a, c);
                case "send_message": return message(a, c);
                case "save_note": return saveNote(a, c);
                case "search_notes": return searchNotes(a, c);
                case "search_library":
                    return LibraryIndex.runSearchTool(a, arg(c, "query"), guard != null ? guard : new WebSecurity.TurnGuard());
                default: return Result.refused("there is no tool " + c.name);
            }
        } catch (ActivityNotFoundException e) {
            return Result.refused("no app on this phone handles " + c.name);
        } catch (Exception e) {
            return Result.refused(c.name + " failed: " + e.getMessage());
        }
    }

    private static String arg(Call c, String name) {
        String v = c.args.get(name);
        return v == null ? "" : v.trim();
    }

    private static Result timer(Activity a, Call c) {
        double minutes;
        try {
            minutes = Double.parseDouble(arg(c, "minutes").replace(',', '.'));
        } catch (NumberFormatException e) {
            return Result.refused("the timer length is not a number");
        }
        if (!(minutes >= 0.1 && minutes <= 1440)) return Result.refused("a timer can be 0.1 to 1440 minutes");
        int seconds = (int) Math.round(minutes * 60);
        a.startActivity(new Intent(AlarmClock.ACTION_SET_TIMER)
                .putExtra(AlarmClock.EXTRA_LENGTH, seconds)
                .putExtra(AlarmClock.EXTRA_SKIP_UI, false));
        String len = seconds % 60 == 0 ? (seconds / 60) + " min" : seconds + " s";
        return new Result("Opened the clock app with a " + len + " timer; the user starts it there.",
                "⏱ Timer " + len + ": opened Clock", false);
    }

    private static final Pattern HHMM = Pattern.compile("^(\\d{1,2})[:.](\\d{2})$");

    private static Result alarm(Activity a, Call c) {
        Matcher m = HHMM.matcher(arg(c, "time"));
        if (!m.matches()) return Result.refused("the alarm time is not HH:MM");
        int h = Integer.parseInt(m.group(1)), min = Integer.parseInt(m.group(2));
        if (h > 23 || min > 59) return Result.refused("the alarm time is not a time of day");
        a.startActivity(new Intent(AlarmClock.ACTION_SET_ALARM)
                .putExtra(AlarmClock.EXTRA_HOUR, h)
                .putExtra(AlarmClock.EXTRA_MINUTES, min)
                .putExtra(AlarmClock.EXTRA_SKIP_UI, false));
        String t = String.format(Locale.US, "%02d:%02d", h, min);
        return new Result("Opened the clock app with an alarm at " + t + "; the user saves it there.",
                "⏰ Alarm " + t + ": opened Clock", false);
    }

    private static Result event(Activity a, Call c) {
        String title = arg(c, "title");
        if (title.isEmpty()) return Result.refused("the event has no title");
        Date start;
        try {
            SimpleDateFormat f = new SimpleDateFormat("yyyy-MM-dd HH:mm", Locale.US);
            f.setLenient(false);
            start = f.parse(arg(c, "start"));
        } catch (ParseException e) {
            return Result.refused("the start is not YYYY-MM-DD HH:MM");
        }
        int minutes = 60;
        if (!arg(c, "minutes").isEmpty()) {
            try {
                minutes = (int) Math.round(Double.parseDouble(arg(c, "minutes")));
            } catch (NumberFormatException ignored) {}
            if (minutes < 5 || minutes > 1440) minutes = 60;
        }
        a.startActivity(new Intent(Intent.ACTION_INSERT)
                .setData(CalendarContract.Events.CONTENT_URI)
                .putExtra(CalendarContract.Events.TITLE, title)
                .putExtra(CalendarContract.EXTRA_EVENT_BEGIN_TIME, start.getTime())
                .putExtra(CalendarContract.EXTRA_EVENT_END_TIME, start.getTime() + minutes * 60_000L));
        String when = new SimpleDateFormat("EEE d MMM HH:mm", Locale.US).format(start);
        return new Result("Opened the calendar with \"" + title + "\" at " + arg(c, "start") + "; the user saves it there.",
                "📅 " + title + ", " + when + ": opened Calendar", false);
    }

    private static final Pattern NUMBER = Pattern.compile("^\\+?[0-9 ()-]{3,}$");

    private static Result message(Activity a, Call c) {
        String to = arg(c, "to"), text = arg(c, "text");
        if (text.isEmpty()) return Result.refused("the message is empty");
        // A name is not looked up in the contacts (that needs the contacts permission); the user picks the person.
        boolean number = NUMBER.matcher(to).matches();
        Uri uri = Uri.parse("smsto:" + (number ? Uri.encode(to.replaceAll("[ ()-]", "")) : ""));
        a.startActivity(new Intent(Intent.ACTION_SENDTO, uri).putExtra("sms_body", text));
        return new Result("Opened Messages with the text" + (number ? " to " + to : "; the user picks " + to) + " and taps Send.",
                "💬 Message" + (to.isEmpty() ? "" : " to " + to) + ": opened Messages" + (number ? "" : ", pick the person there"), false);
    }

    // Notes: a JSON array of {"t": text, "at": millis} in the app's own files folder.

    private static File notesFile(Activity a) {
        return new File(a.getFilesDir(), "notes.json");
    }

    private static JSONArray loadNotes(Activity a) {
        try {
            return readNotes(a);
        } catch (Exception e) {
            return new JSONArray();
        }
    }

    /** The saved notes for NotesMemory: ids from 1 in file order, told = when saved. Empty when there are none. */
    static List<NotesMemory.Note> notesForLookup(Activity a) {
        JSONArray arr = loadNotes(a);
        List<NotesMemory.Note> out = new ArrayList<>();
        for (int i = 0; i < arr.length(); i++) {
            JSONObject o = arr.optJSONObject(i);
            if (o != null && !o.optString("t").trim().isEmpty()) {
                out.add(new NotesMemory.Note(i + 1, o.optString("t"), o.optLong("at")));
            }
        }
        return out;
    }

    /** Throws when the file exists but cannot be read or parsed; an absent file is an empty list. */
    private static JSONArray readNotes(Activity a) throws Exception {
        File f = notesFile(a);
        if (!f.exists()) return new JSONArray();
        return new JSONArray(new String(Files.readAllBytes(f.toPath()), StandardCharsets.UTF_8));
    }

    private static Result saveNote(Activity a, Call c) throws Exception {
        String text = arg(c, "text");
        if (text.isEmpty()) return Result.refused("the note is empty");
        JSONArray notes;
        String keptAs = null;
        try {
            notes = readNotes(a);
        } catch (Exception e) {
            // Unreadable or damaged: keep the old file aside instead of writing over it.
            File aside = new File(a.getFilesDir(), "notes-damaged-" + System.currentTimeMillis() + ".json");
            if (!notesFile(a).renameTo(aside)) throw new IllegalStateException("the notes file can't be read and could not be kept aside");
            keptAs = aside.getName();
            notes = new JSONArray();
        }
        notes.put(new JSONObject().put("t", text).put("at", System.currentTimeMillis()));
        File tmp = new File(a.getFilesDir(), "notes.json.tmp");
        Files.write(tmp.toPath(), notes.toString().getBytes(StandardCharsets.UTF_8));
        if (!tmp.renameTo(notesFile(a))) throw new IllegalStateException("could not write the notes file");
        if (keptAs != null) {
            return new Result("Saved. The old notes file could not be read; it was kept as " + keptAs + ".",
                    "📝 Saved: " + text + " (old notes file was damaged, kept as " + keptAs + ")", false);
        }
        return new Result("Saved.", "📝 Saved: " + text, false);
    }

    private static Set<String> words(String s) {
        Set<String> out = new HashSet<>();
        for (String w : s.toLowerCase(Locale.ROOT).split("[^\\p{L}\\p{N}]+")) {
            if (w.length() >= 3) out.add(w.length() > 5 ? w.substring(0, 5) : w);
        }
        return out;
    }

    private static Result searchNotes(Activity a, Call c) throws JSONException {
        JSONArray notes = loadNotes(a);
        Set<String> q = words(arg(c, "query"));
        List<String> hits = new ArrayList<>();
        for (int i = notes.length() - 1; i >= 0 && hits.size() < 5; i--) {
            String t = notes.getJSONObject(i).optString("t");
            Set<String> w = words(t);
            w.retainAll(q);
            if (!w.isEmpty() || q.isEmpty()) hits.add(t);
        }
        if (hits.isEmpty()) return new Result("No saved note matches.", "🔎 Notes: nothing found", true);
        StringBuilder sb = new StringBuilder("Saved notes:");
        for (String h : hits) sb.append("\n- ").append(h);
        return new Result(sb.toString(), "🔎 Notes: " + hits.size() + " found", true);
    }
}
