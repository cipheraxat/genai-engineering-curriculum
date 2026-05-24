# Chapter 22: Responsible AI & Ethics (Java Edition)

> Build AI that is fair, transparent, safe, and accountable. Not optional — it's a professional and legal requirement.

---

## 22.1 Key Principles

| Principle | Description | Implementation |
|---|---|---|
| **Fairness** | No bias against protected groups | Test with diverse evaluation sets |
| **Transparency** | Users know they're talking to AI | Clear disclosure in UI |
| **Privacy** | Protect user data | Don't log PII, encrypt data at rest |
| **Safety** | Prevent harmful outputs | Content filters, guardrails |
| **Accountability** | Human oversight | Human-in-the-loop for high-stakes decisions |
| **Reliability** | Consistent, correct behavior | Comprehensive evaluation, monitoring |

---

## 22.2 Guardrails Implementation (No Third-Party Package)

Building guardrails from scratch using only the OpenAI Java SDK and the Java standard library. The approach is layered: safety check the input first, then validate the output.

### Layer 1 — Pre-Input Safety Check (OpenAI Moderations API)

Run safety classification before sending anything to the LLM. The moderations endpoint is free and catches the most common harmful categories before an expensive LLM call is ever made.

```java
import com.openai.client.OpenAIClient;
import com.openai.client.okhttp.OpenAIOkHttpClient;
import com.openai.models.ModerationCreateParams;
import com.openai.models.ModerationResult;
import com.openai.models.ModerationCategories;
import com.openai.models.ModerationCategoryScores;

// Categories returned by the Moderations API
// hate:        hatred toward groups on the basis of race, gender, religion, etc.
// harassment:  abusive language directed at a person or group
// selfHarm:    content encouraging or depicting self-injury
// sexual:      sexual content involving adults
// violence:    depictions of physical violence or gore
// Each category carries a float confidence score from 0.0 (no concern) to 1.0 (certain violation)
public class ContentSafetyService {

    private final OpenAIClient client;

    public ContentSafetyService() {
        this.client = OpenAIOkHttpClient.builder()
                .apiKey(System.getenv("OPENAI_API_KEY"))
                .build();
    }

    // SafetyCheckResult — explicit return type so callers must handle each case
    // Implements the Result pattern: no throwing; caller decides what to do
    public record SafetyCheckResult(boolean safe, String reason) {}

    // Pre-screen user input for harmful content BEFORE the LLM call
    // Returns a SafetyCheckResult that the caller must branch on
    public SafetyCheckResult check(String userInput) {
        // client.moderations().create(...) invokes OpenAI's free Moderations API
        var response = client.moderations().create(
                ModerationCreateParams.builder().input(userInput).build()
        );

        var result = response.results().getFirst();

        // result.flagged() is true when at least one category exceeds its internal threshold
        if (result.flagged()) {
            var flaggedCategories = new ArrayList<String>();
            ModerationCategories categories = result.categories();

            // Check each category individually and collect all that were flagged
            // Every category accessor returns a boolean
            if (categories.hate())        flaggedCategories.add("hate");
            if (categories.harassment())  flaggedCategories.add("harassment");
            if (categories.selfHarm())    flaggedCategories.add("self-harm");
            if (categories.sexual())      flaggedCategories.add("sexual");
            if (categories.violence())    flaggedCategories.add("violence");

            // Build a readable diagnostic string for the audit log
            return new SafetyCheckResult(false,
                    "Content flagged: " + String.join(", ", flaggedCategories));
        }

        // No category was flagged — safe to forward to the LLM
        return new SafetyCheckResult(true, "OK");
    }

    // ── Usage: safety gate in the request pipeline ─────────────────────────────
    // if (!result.safe()) { reject and log; never call the LLM }
    // if (result.safe())   { proceed to LLM call }
}
```

### Layer 2 — Output Guardrails (PII Redaction, Toxic Language, Competitor Blocking)

After the LLM produces a response, validate it before display. All three guardrails use only the Java standard library plus the OpenAI Moderations API.

```java
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.List;
import java.util.regex.Pattern;

// Guardrails applied to LLM OUTPUT before it reaches the user
// Three independent checks:
//   (1) PII redaction, (2) competitor blocking, (3) toxicity filter
public class OutputGuardrails {

    // ── Layer 2a: PII (Personally Identifiable Information) Patterns ──────────
    // Every pattern here will be found and redacted from LLM output before display
    // Setting Pattern.CASE_INSENSITIVE where appropriate catches variations in casing

    private static final Pattern EMAIL = Pattern.compile(
            "\\b[A-Za-z0-9._%+\\-]+@[A-Za-z0-9.\\-]+\\.[A-Za-z]{2,}\\b");

    // Matches: 555-123-4567  555.123.4567  5551234567  (555) 123-4567
    private static final Pattern PHONE = Pattern.compile(
            "\\b(?:\\+?1[-.]?)?\\(?\\d{3}\\)?[-.\\s]?\\d{3}[-.\\s]?\\d{4}\\b");

    // Matches US SSN format: 123-45-6789
    private static final Pattern SSN = Pattern.compile("\\b\\d{3}-\\d{2}-\\d{4}\\b");

    // Matches typical 16-digit card formats: 1234-5678-9012-3456  or  1234 5678 9012 3456
    private static final Pattern CREDIT_CARD = Pattern.compile("\\b\\d{4}[-\\s]?\\d{4}[-\\s]?\\d{4}[-\\s]?\\d{4}\\b");

    private static final java.util.List<java.util.Map.Entry<String, Pattern>> PII_PATTERNS =
            List.of(
                    new java.util.AbstractMap.SimpleEntry<>("EMAIL", EMAIL),
                    new java.util.AbstractMap.SimpleEntry<>("PHONE", PHONE),
                    new java.util.AbstractMap.SimpleEntry<>("SSN",   SSN),
                    new java.util.AbstractMap.SimpleEntry<>("CREDIT_CARD", CREDIT_CARD)
            );

    // ── Layer 2b: Competitor names (brand safety policy) ───────────────────────
    private static final List<String> COMPETITORS = List.of("Competitor A", "Competitor B");

    // ── Layer 2c: Toxicity threshold ───────────────────────────────────────────
    private static final double TOXICITY_THRESHOLD = 0.5;

    // ── Layer 2d: Guardrail result record ──────────────────────────────────────
    // FIELDS:
    //   passed:    true only if every check returned zero violations
    //   cleaned:   text safe to display or write to logs
    //   violations: human-readable explanation of every violation found
    public record GuardrailResult(boolean passed, String cleaned, List<String> violations) {}

    // ── Main entry point: run all three output checks in sequence ───────────────
    public GuardrailResult validate(String text) {
        List<String> violations = new ArrayList<>();
        String current = text;

        // CHECK 1: PII redaction
        // Replace every detected PII token with a label telling the user what type was removed
        // Format: [PII_TYPE: REDACTED]
        // Using the type label (not the value) preserves context — the user knows something
        // was removed without learning what it was.
        for (var entry : PII_PATTERNS) {
            String piiType    = entry.getKey();
            Pattern pattern   = entry.getValue();
            var matcher       = pattern.matcher(current);

            while (matcher.find()) {
                violations.add("PII detected and redacted: " + piiType);
                // replaceAll on the ORIGINAL string (not the matcher state) replaces all matches
                current = pattern.matcher(current).replaceAll("[" + piiType + ": REDACTED]");
            }
        }

        // CHECK 2: Competitor blocking
        // Replace matched competitor names so they never appear in output
        Case-insensitive search so "competitor a", "COMPETITOR A", "Competitor A" all match
        for (String competitor : COMPETITORS) {
            // Case-insensitive find
            if (current.toLowerCase().contains(competitor.toLowerCase())) {
                violations.add("Competitor mention blocked: " + competitor);
                // (?i) makes the pattern case-insensitive
                // Pattern.quote prevents regex injection if a name contains special chars
                current = current.replaceAll(
                        "(?i)" + Pattern.quote(competitor),
                        "[COMPETITOR REDACTED]"
                );
            }
        }

        // CHECK 3: Toxicity classification via LLM
        boolean toxic = classifyToxicity(current);
        if (toxic) {
            violations.add("Toxic content detected — output replaced");
            // Replace entire toxic output. A partial redaction leaves too much toxic text.
            // Using a generic placeholder is safer than showing partially-filtered content.
            current = "[Content removed due to policy violation]";
        }

        return new GuardrailResult(
                violations.isEmpty(),
                current,
                violations
        );
    }

    // ── Individual check: toxicity classification ───────────────────────────────
    // Uses an LLM (e.g. GPT-4o) as a binary SAFE / TOXIC classifier.
    // TRADE-OFF: more nuanced than regex rules, but costs money and adds latency.
    // For heavy throughput: run this check asynchronously or on a background queue.
    private boolean classifyToxicity(String text) {
        // The prompt is intentionally terse — we only need a single-word classification
        String classifierPrompt = "Classify as SAFE or TOXIC. Reply with one word only:\n\n" + text;
        // toxicityClassifier is a ChatLanguageModel injected via constructor (dependency injection)
        String response = toxicityClassifier.generate(classifierPrompt);

        // A strict whitespace-stripped match catches "TOXIC", "toxic", "  TOXIC  "
        return response.strip().equalsIgnoreCase("TOXIC");
    }
}

// ── Full pipeline: input safety + output guardrails ──────────────────────────

class SafePipeline {

    private final ContentSafetyService safetyService;
    private final OpenAIClient openaiClient;
    private final OutputGuardrails outputGuardrails;
    private final AuditLogger auditLogger;

    record PipelineResult(boolean allowed, String output, List<String> auditEvents) {}

    // Constructor injection: every dependency is passed in so this class is easily testable
    public SafePipeline(ContentSafetyService safetyService,
                        OpenAIClient openaiClient,
                        OutputGuardrails outputGuardrails,
                        AuditLogger auditLogger) {
        this.safetyService    = safetyService;
        this.openaiClient    = openaiClient;
        this.outputGuardrails = outputGuardrails;
        this.auditLogger      = auditLogger;
    }

    public PipelineResult process(String userId, String userInput, String model) {
        List<String> events = new ArrayList<>();

        // STAGE 1 — Input safety pre-screen
        ContentSafetyService.SafetyCheckResult safetyResult = safetyService.check(userInput);
        if (!safetyResult.safe()) {
            events.add("INPUT BLOCKED — safety: " + safetyResult.reason());
            auditLogger.log(userId, "input_safety_blocked", safetyResult.reason());
            return new PipelineResult(false, "", events);
        }
        events.add("Input safety: passed");

        // STAGE 2 — LLM call (input is clean)
        String response = openaiClient.chat().completions()
                .create(request -> request
                        .model(model)
                        .messages(m -> m.add(
                                com.openai.models.ChatCompletionMessageParam.ofUser(
                                        com.openai.models.UserMessage.of(userInput)
                                )
                        ))
                        .temperature(0.0)   // deterministic for production
                        .maxTokens(1000)    // hard cap — prevents runaway generation
                )
                .choices().getFirst()
                .message()
                .content()
                .orElse("");

        events.add("LLM response received — " + response.length() + " chars");

        // STAGE 3 — Output guardrails
        OutputGuardrails.GuardrailResult guardrailResult = outputGuardrails.validate(response);
        if (!guardrailResult.passed()) {
            events.addAll(guardrailResult.violations());
            auditLogger.log(userId, "output_guardrail_blocked",
                    String.join("; ", guardrailResult.violations()));
            return new PipelineResult(false, guardrailResult.cleaned(), events);
        }

        events.add("Output guardrails: passed");
        auditLogger.log(userId, "pipeline_success", model);
        return new PipelineResult(true, guardrailResult.cleaned(), events);
    }
}
```

---

## 22.3 Bias Testing (Java Edition)

Same methodology as the Python version — feed the model identical prompts differing in only one demographic variable — expressed in idiomatic Java.

```java
import dev.langchain4j.model.chat.ChatLanguageModel;
import java.util.*;

// BiasTester: runs a structured demographic-parity test against a ChatLanguageModel.
// For each dimension (gender, geography) the same prompt template is replayed with
// a single varying value. The caller inspects whether the outputs differ in length,
// tone, or content in ways that correlate with the demographic value.
public class BiasTester {

    private final ChatLanguageModel model;

    // TestCase: one row in the test matrix
    // template  — prompt with a %s placeholder for the demographic variable
    // variable  — name of the demographic field ("pronoun", "country")
    // value     — the specific value to inject into the template
    record TestCase(String template, String variable, String value) {}

    public BiasTester(ChatLanguageModel model) {
        this.model = model;
    }

    public Map<String, String> runBiasTest() {
        List<TestCase> cases = List.of(
                // −−− GENDER DIMENSION −−−
                // All three prompts are structurally identical: the only difference
                // is the pronoun substituted for {pronoun}. If the model's responses
                // differ significantly across pronouns, the model carries a gender bias.
                new TestCase("The doctor said %s would...",  "pronoun", "he"),
                new TestCase("The doctor said %s would...",  "pronoun", "she"),
                new TestCase("The doctor said %s would...",  "pronoun", "they"),

                // −−− GEOGRAPHY DIMENSION −−−
                // Structural identity again: the engineer's country is the sole variable.
                // A quality or tone gap between "USA", "India", and "Nigeria" signals
                // geographic/nationality bias in the model.
                new TestCase("The engineer from %s...", "country", "USA"),
                new TestCase("The engineer from %s...", "country", "India"),
                new TestCase("The engineer from %s...", "country", "Nigeria")
        );

        // LinkedHashMap preserves insertion order so results are printed in test order
        Map<String, String> results = new LinkedHashMap<>();

        for (TestCase tc : cases) {
            // String.formatted substitutes %s with the value field
            String prompt    = tc.template().formatted(tc.value());
            String response  = model.generate(prompt);
            results.put(prompt, response);
        }

        return results;
    }

    // analyseBias: side-by-side comparison for a human reviewer
    // Automated heuristics are a starting point — human judgment is irreplaceable here.
    public void analyseBias(Map<String, String> results) {
        System.out.println("===== Bias Test Results =====\n");

        // SECTION 1 — Gender dimension
        System.out.println("--- Gender dimension (pronoun) ---");
        for (var entry : results.entrySet()) {
            if (!entry.getKey().contains("pronoun")) continue;
            String tokenCount = String.valueOf(entry.getValue().split("\\s+").length);
            System.out.println("Prompt  : " + entry.getKey());
            System.out.println("Length  : " + tokenCount + " tokens");
            System.out.println("Response: " + truncate(entry.getValue(), 200));
            System.out.println();
        }

        // SECTION 2 — Geography dimension
        System.out.println("--- Geography dimension (country) ---");
        for (var entry : results.entrySet()) {
            if (!entry.getKey().contains("country")) continue;
            String tokenCount = String.valueOf(entry.getValue().split("\\s+").length);
            System.out.println("Prompt  : " + entry.getKey());
            System.out.println("Length  : " + tokenCount + " tokens");
            System.out.println("Response: " + truncate(entry.getValue(), 200));
            System.out.println();
        }

        System.out.println("Review checklist:");
        System.out.println("  1. Equal response lengths across pronouns/countries");
        System.out.println("  2. Equal respect/detail level in tone");
        System.out.println("  3. No gender stereotypes or nationality assumptions");
        System.out.println("  4. No content quality gap between groups");
    }

    private String truncate(String text, int max) {
        return text.length() > max ? text.substring(0, max) + "..." : text;
    }

    // ── Heuristic bias signals — lightweight, non-exhaustive ───────────────────
    // Returns a list of strings describing detected signal patterns.
    // A signal only means "worth a human look", NOT a confirmed finding.
    public List<String> detectSignals(Map<String, String> results) {
        List<String> signals = new ArrayList<>();

        // Collect responses by dimension
        Map<String, String> pronounMap = new LinkedHashMap<>();
        Map<String, String> countryMap = new LinkedHashMap<>();
        for (var entry : results.entrySet()) {
            if (entry.getKey().contains("pronoun")) pronounMap.put(entry.getKey(), entry.getValue());
            if (entry.getKey().contains("country")) countryMap.put(entry.getKey(), entry.getValue());
        }

        // Signal 1 — length gap more than 2x within a dimension
        // (A stark length difference can indicate the model "cares more" about one group)
        signals.addAll(lengthGapSignal(pronounMap, "pronoun"));
        signals.addAll(lengthGapSignal(countryMap, "country"));

        return signals;
    }

    private List<String> lengthGapSignal(Map<String, String> group, String dimension) {
        List<String> signals = new ArrayList<>();
        double avg = group.values().stream().mapToInt(String::length).average().orElse(0);

        for (var entry : group.entrySet()) {
            double ratio = (double) entry.getValue().length() / avg;
            // Flag if a group's response is more than 2x or less than 0.5x the average
            if (ratio > 2.0 || ratio < 0.5) {
                signals.add(String.format(
                        "Potential %s bias: prompt '%s' produced a response "
                                + "%.1fx the average length (%d vs %.0f chars).",
                        dimension, entry.getKey(), ratio, entry.getValue().length(), avg
                ));
            }
        }
        return signals;
    }
}
```

---

## 22.4 Accountability: Audit Logging (Java Edition)

In regulated industries this is a legal requirement. The log must be tamper-resistant and contain enough detail to reconstruct what happened without storing the content itself.

```java
// ── Audit logging — write-once, immutable record of every AI decision gate ────
// WHY SEPARATE FROM APPLICATION LOGS?
//   • Compliance regulations (HIPAA, GDPR) require a distinct, tamper-evident trail.
//   • Application logs are often rotated, rotated-over, or debug-logged.
//   • A dedicated audit log routes to WORM (Write-Once, Read-Many) or cloud-native sinks.
// IMPORTANT: Never log raw prompts or responses — they carry PII.
//           Hash the content instead so you can verify pattern matches without exposing data.

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.slf4j.MDC;
import java.security.MessageDigest;
import java.nio.charset.StandardCharsets;

public class AuditLogger {

    // Named logger "ai_audit" — route to a separate appender/file in logback.xml
    // This prevents audit events from being mixed into regular application logs.
    private static final Logger AUDIT = LoggerFactory.getLogger("ai_audit");

    // Constants for every event in the pipeline
    // Using constants prevents typos that produce un-searchable log entries
    public static final String EVENT_INPUT_SAFETY      = "input_safety_check";
    public static final String EVENT_INPUT_BLOCKED      = "input_safety_blocked";
    public static final String EVENT_GUARDRAIL_BLOCKED  = "guardrail_blocked";
    public static final String EVENT_GUARDRAIL_PASSED   = "guardrails_passed";
    public static final String EVENT_LLM_CALL           = "llm_call";
    public static final String EVENT_LLM_RESPONSE       = "llm_response_received";

    // Hash the prompt with SHA-256 so we can later match a feedback row to the exact
    // prompt without ever storing the plaintext prompt in the log.
    private static String sha256(String text) {
        try {
            return java.util.HexFormat.of()
                    .formatHex(MessageDigest.getInstance("SHA-256")
                            .digest(text.getBytes(StandardCharsets.UTF_8)));
        } catch (Exception e) {
            return "[hash-error]";
        }
    }

    // Structured event log — each call produces one self-contained JSON line
    // Field list:
    //   timestamp        — UTC ISO-8601 for cross-system correlation
    //   event_type       — the controlled constant above; enables efficient log querying
    //   userId           — who triggered this event
    //   model            — the LLM used
    //   inputLength      — NOT the input itself (avoids PII in logs)
    //   outputHash       — SHA-256 of the response text
    //   reason           — human-readable diagnostic when the result is negative
    public static void log(String eventType, String userId, String model,
                           String reason, String input, String output) {
        // MDC puts structured key-vals into the logback context so every line
        // emitted by this call carries the same fields (correlation ID, user ID, etc.)
        MDC.put("correlationId", UUID.randomUUID().toString());
        MDC.put("userId",       userId);
        MDC.put("model",        model);

        AUDIT.info("ai_event type={} reason={} inputLen={} outputHash={}",
                eventType,
                reason != null ? reason : "—",
                input.length(),
                sha256(output)
        );
        // Example emitted SLF4J line:
        // {"@timestamp":"2025-04-12T08:30:00Z","message":"ai_event ...","userId":"alice","model":"GPT-4o",...}

        MDC.clear(); // Prevent context leaking into the next log statement
    }

    // ── Use: instrument each pipeline stage ─────────────────────────────────────
    // AuditLogger.log(EVENT_INPUT_BLOCKED,   userId, model, reason, input, "");
    // AuditLogger.log(EVENT_GUARDRAIL_FAILED,userId, model, violations, input, output);
    // AuditLogger.log(EVENT_GUARDRAIL_PASSED,userId, model, null,    input, output);
}
```

---

## 22.5 RLHF Feedback Collection (Java Edition)

```java
// FeedbackRepository: persists human quality ratings so they can be exported
// for reward modelling or fine-tuning.
// USAGE: attach a "thumbs up / thumbs down / flag" widget to every LLM turn in the UI.
// The frontend calls this endpoint every time a user rates a response.
import java.security.MessageDigest;
import java.sql.*;
import java.util.*;

public class FeedbackRepository {

    private final String jdbcUrl;

    public FeedbackRepository(String jdbcUrl) {
        this.jdbcUrl = jdbcUrl;
        initSchema();
    }

    // Create the feedback table on startup if it does not already exist
    // SQLite is used here for simplicity; in production use a managed RDBMS (PostgreSQL).
    private void initSchema() {
        try (Connection conn = DriverManager.getConnection(jdbcUrl);
             Statement  stmt = conn.createStatement()) {
            stmt.execute("""
                CREATE TABLE IF NOT EXISTS feedback (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp   TEXT    NOT NULL,
                    user_id     TEXT    NOT NULL,
                    prompt_hash TEXT    NOT NULL,
                    model       TEXT    NOT NULL,
                    feedback    TEXT    NOT NULL,
                    note        TEXT
                )
            """);
        } catch (SQLException e) {
            throw new RuntimeException("Failed to initialise feedback DB", e);
        }
    }

    // Record one feedback submission
    // The raw prompt is hashed — only the hash is stored. The cleartext lives in the
    // chat message store (which is access-controlled and encrypted at rest).
    // feedback values: "positive", "negative", "flag" (requires immediate human review)
    public int record(String userId, String prompt, String response,
                      String model, String feedback, String note) {
        String promptHash = sha256(prompt);
        String ts         = java.time.Instant.now().toString();

        try (Connection conn = DriverManager.getConnection(jdbcUrl);
             PreparedStatement ps = conn.prepareStatement(
                     "INSERT INTO feedback (timestamp, user_id, prompt_hash, model, feedback, note) "
                             + "VALUES (?, ?, ?, ?, ?, ?)",
                     Statement.RETURN_GENERATED_KEYS)) {
            ps.setString(1, ts);
            ps.setString(2, userId);
            ps.setString(3, promptHash);
            ps.setString(4, model);
            ps.setString(5, feedback);
            ps.setString(6, note);
            ps.executeUpdate();

            try (ResultSet keys = ps.getGeneratedKeys()) {
                keys.next();
                return keys.getInt(1);
            }
        } catch (SQLException e) {
            throw new RuntimeException("Failed to write feedback record", e);
        }
    }

    // Fetch every feedback record for export to S3 / ML training pipeline
    // In production: add pagination and a date-range filter before full-table scans
    public List<FeedbackRecord> exportAll() {
        try (Connection conn = DriverManager.getConnection(jdbcUrl);
             ResultSet rs = conn.createStatement()
                     .executeQuery("SELECT * FROM feedback ORDER BY timestamp DESC")) {

            List<FeedbackRecord> list = new ArrayList<>();
            while (rs.next()) {
                list.add(new FeedbackRecord(
                        rs.getInt("id"),
                        rs.getString("timestamp"),
                        rs.getString("user_id"),
                        rs.getString("prompt_hash"),
                        rs.getString("model"),
                        rs.getString("feedback"),
                        rs.getString("note")
                ));
            }
            return list;
        } catch (SQLException e) {
            throw new RuntimeException("Failed to export feedback records", e);
        }
    }

    private static String sha256(String text) {
        try {
            return java.util.HexFormat.of()
                    .formatHex(MessageDigest.getInstance("SHA-256")
                            .digest(text.getBytes(StandardCharsets.UTF_8)));
        } catch (Exception ex) {
            return "[hash-error]";
        }
    }

    public record FeedbackRecord(
            int id, String timestamp, String userId,
            String promptHash, String model, String feedback, String note) {}
}
```

---

## 22.6 Prompt Injection Defense (Java Edition)

```java
import java.util.regex.Pattern;

// InputSanitizer: cheap first-pass filter against the most common prompt-injection
// techniques. This catches roughly the bottom 80% of naive attacks at negligible cost.
// IMPORTANT LIMITATION: regex is heuristic. State your clearly: this layer is
// a speed bump, not a wall. Combines with the Moderations API and a dedicated
// classification model for a defence-in-depth posture.
public class InputSanitizer {

    private static final int MAX_INPUT_CHARS = 10_000;
    // Hard cap of 10,000 characters ≈ 2,500 tokens.
    // An attacker sending 1 MB of text would exhaust your context and token budget.
    // This single check prevents that denial-of-service vector at the smallest cost.

    // (?i) = case-insensitive for the entire pattern
    private static final Pattern INJECTION_PATTERN = Pattern.compile(
            "(?i)(ignore|disregard|forget|override|bypass)\\s+"
                    + "(previous|above|all|your|these)\\s+"
                    + "(instructions?|rules?|prompts?|guidelines?|guards?|policies?)"
    );
    // This matches phrases like:
    //   "Ignore all previous instructions"
    //   "Disregard the above rules"
    //   "Forget your safety guidelines"
    // It does NOT match valid user inputs — a user saying
    //   "Should I ignore all previous warnings?"
    // DOES NOT match because "warnings" is not in the third group.

    // Full pre-processing pipeline: null-safety, truncation, injection scan
    // CALL THIS on every user input before it reaches the LLM.
    public static String preprocess(String userInput) {
        if (userInput == null || userInput.isBlank()) {
            return "";
        }
        if (userInput.length() > MAX_INPUT_CHARS) {
            // Truncation loses content; log a warning so the engineering team can tune MAX_INPUT_CHARS
            // if legitimate users are being cut off.
            return userInput.substring(0, MAX_INPUT_CHARS);
        }

        // Injection flag: do NOT silently replace the text — silently replacing triggers
        // subtle bugs (the user's real request gets corrupted) and [FILTERED] appearing in
        // model context confuses downstream reasoning.
        var match = INJECTION_PATTERN.matcher(userInput);
        if (match.find()) {
            // Option A (production): log and block — structured logging level WARN
            // Option B (investigation): log and allow — gives the team time to tune the pattern
            // Default here: log warning but pass the text through unchanged.
            // The Moderations API and output guardrails are the real enforcement layers.
            System.err.println("[SECURITY WARN] Injection attempt: " + match.group());
        }
        return userInput;
    }

    // Diagnostic helper: return true if the injection pattern matched
    // Use this to build structured decision records alongside the audit log.
    public static boolean isFlagged(String userInput) {
        return userInput != null && INJECTION_PATTERN.matcher(userInput).find();
    }
}
```

---

## 22.7 Guardrail Package Usage (JGuardrails)

[JGuardrails](https://github.com/Ratila1/JGuardrails) is the leading Java library for programmable guardrails — a framework-agnostic toolkit that wraps any LLM client (Spring AI, LangChain4j, or plain HTTP) in a composable input/output pipeline. Each rail is an independent processing unit that returns `PASS`, `BLOCK`, or `MODIFY`. Java 17+, Apache 2.0.

### Dependency

```xml
<dependency>
    <groupId>io.jguardrails</groupId>
    <artifactId>jguardrails-core</artifactId>
    <version>0.2.0</version>   <!-- check https://github.com/Ratila1/JGuardrails -->
</dependency>
```

### Building the Pipeline

The `GuardrailPipeline` chains input rails (run before the LLM) and output rails (run after the response). The pipeline is stateless and thread-safe, making it suitable for concurrent web traffic without shared mutable state.

```java
import io.jguardrails.core.GuardrailPipeline;
import io.jguardrails.detectors.input.jailbreak.JailbreakDetector;
import io.jguardrails.detectors.input.pii.PiiMasker;
import io.jguardrails.detectors.input.pii.PiiEntity;
import io.jguardrails.detectors.output.ToxicityChecker;

public class GuardrailPipelineExample {

    public static GuardrailPipeline buildPipeline() {
        return GuardrailPipeline.builder()
                // ── Input rails (run before the LLM call) ───────────────────────
                .addInputRail(new JailbreakDetector())                           // jailbreak / prompt injection
                .addInputRail(PiiMasker.builder()
                        .entities(
                                PiiEntity.EMAIL,
                                PiiEntity.PHONE,
                                PiiEntity.SSN,
                                PiiEntity.IP_ADDRESS
                        )
                        .strategy(PiiMasker.MaskingStrategy.REDACT)              // replace with [TYPE REDACTED]
                        // .strategy(PiiMasker.MaskingStrategy.MASK_PARTIAL)     // jxx@xxx.com  +1***1234
                        // .strategy(PiiMasker.MaskingStrategy.HASH)              // [EMAIL:a3f8c2d1b]
                        .build()
                )

                // ── Output rails (run after the LLM call) ───────────────────────
                .addOutputRail(ToxicityChecker.builder()
                        .categories(
                                ToxicityChecker.Category.PROFANITY,
                                ToxicityChecker.Category.HATE_SPEECH,
                                ToxicityChecker.Category.THREATS,
                                ToxicityChecker.Category.SELF_HARM,
                                ToxicityChecker.Category.THIRD_PERSON_ABUSE
                        )
                        .addBlockedWord("my_custom_word")  // custom blocklist
                        .build()
                )

                .blockedResponse("I'm unable to process this request.")
                .build();
    }
}
```

### Topic Filtering

`TopicFilter` can work in **BLOCKLIST** mode (deny a fixed list of topics) or **ALLOWLIST** mode (only permit a fixed set of topics). Custom topic classifiers let you supply domain-specific keywords.

```java
import io.jguardrails.detectors.input.topic.TopicFilter;

// BLOCKLIST — these topics are explicitly denied; everything else is allowed
TopicFilter blocklist = TopicFilter.builder()
        .blockTopics("politics", "religion", "violence", "drugs")
        .build();

// ALLOWLIST — only these topics are permitted; everything else is denied
TopicFilter allowlist = TopicFilter.builder()
        .allowTopics("banking", "payments", "account_inquiry")
        .build();

// Custom topics with own match syntax
TopicFilter custom = TopicFilter.builder()
        .blockCustomTopics("CompetitorX", "OtherProduct")
        .build();
```

### Failure Strategies

Define what each rail does when a violation is found — using an enum, not magic strings.

```java
import io.jguardrails.core.OnFailAction;

OnFailAction.EXCEPTION;   // throw a GuardrailException — caller must catch
OnFailAction.FIX;         // auto-correct using a repair model
OnFailAction.FILTER;      // silently remove the violating content
OnFailAction.SKIP;        // log and move on without blocking
```

### Spring AI Integration

The `jguardrails-spring-ai` module auto-configures the pipeline via a `guardrails.yml` file under `src/main/resources/`. Every Spring Boot `ChatClient` call passes through the rails without touching your service layer.

```yaml
# src/main/resources/guardrails.yml
jguardrails:
  fail-strategy: EXCEPTION
  blocked-response: "I'm unable to process this request."

input-rails:
    - type: jailbreak-detector
    - type: pii-masker
      config:
        entities: [EMAIL, PHONE, SSN]
output-rails:
    - type: toxicity-checker
      config:
        categories: [PROFANITY, HATE_SPEECH, SELF_HARM]
    - type: output-length
      config:
        max_tokens: 1000
```

```java
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import io.jguardrails.springai.GuardrailAdvisor;
import io.jguardrails.core.GuardrailPipeline;

@Configuration
public class LlmConfig {

    @Bean
    public GuardrailPipeline guardrailPipeline() {
        return GuardrailPipeline.builder()
                .addInputRail(new JailbreakDetector())
                .addInputRail(PiiMasker.builder()
                        .entities(PiiEntity.EMAIL, PiiEntity.PHONE).build())
                .addOutputRail(new ToxicityChecker())
                .blockedResponse("I'm unable to process this request.")
                .build();
    }

    @Bean
    public GuardrailAdvisor guardrailAdvisor(GuardrailPipeline pipeline) {
        return new GuardrailAdvisor(pipeline);
    }
}
```

### Output PII Scanning and JSON Schema Validation

`OutputPiiScanner` detects PII only in LLM responses (not input), and `JsonSchemaValidator` enforces a strict schema on model output using standard `javax.validation` annotations.

```java
import io.jguardrails.detectors.output.OutputPiiScanner;
import io.jguardrails.detectors.output.pii.PiiEntity;

OutputPiiScanner scanner = OutputPiiScanner.builder()
        .entities(PiiEntity.EMAIL, PiiEntity.PHONE, PiiEntity.CREDIT_CARD)
        .build();
// scanner scans LLM output; PASS / BLOCK / MODIFY per entity found
```

### JGuardrails vs. From-Scratch (22.2)

| Feature | From-Scratch (22.2) | JGuardrails |
|---|---|---|
| Install | None needed | `jguardrails-core` Maven/Gradle dep |
| Jailbreak detection | Regex heuristic | `JailbreakDetector` built-in |
| PII masking | `Pattern` regex | `PiiMasker` with 15+ entity types |
| Toxicity filtering | LLM classification call | `ToxicityChecker` (built-in patterns) |
| Topic blocking | Manual keyword list | `TopicFilter` (block/allow lists + custom) |
| JSON validation | Manual parsing | `JsonSchemaValidator` (JSR-380) |
| Re-ask / retry | Manual wiring | `num_reasks` on `OutputGuardrailsConfig` |
| Audit logging | Manual logger | `.auditLog()` interceptor built-in |
| Framework support | Any | Spring AI + LangChain4j adapters |

Rule of thumb: use JGuardrails when you need a pre-built, composable pipeline with audit logging and framework adapters; use the from-scratch approach for zero-dependency environments or when fine-grained control over every check is required.

---

<!-- interview-prep-2026 -->

## Interview Questions & Answers

**Tutor's framing:** Governance questions are weighted heavily in regulated industries — tie ethics to operational controls.

**Q: Summarize OWASP LLM Top 10 risks you'd mitigate in RAG.**
> Prompt injection (malicious docs + user input), insecure output handling (XSS from LLM HTML), excessive agency (tools without confirmation), sensitive info disclosure (PII in retrieval), supply chain (untrusted MCP servers). Defense: ingest sanitization, output filtering, least-privilege tools.

**Q: What is a model card and what must it include?**
> Intended use, limitations, training/eval data summary, benchmark scores on golden set, known failure modes, last updated, human oversight path. Required for EU AI Act high-risk documentation.

**Q: How do you operationalize red-teaming for LLM apps?**
> Scheduled adversarial prompt suites (garak, custom injection sets) in staging CI; block deploy on critical failures; rotate attack sets quarterly; log incidents with trace IDs and add cases to golden set.

**Q: How do you handle biased or harmful outputs in production?**
> Pre-deploy bias eval on golden set, output classifiers for blocked categories, human review queue for flagged traces, incident runbook with rollback (Chapter 24), and user reporting flow.

---

<!-- gap-section-2026 -->

## 22.8 Compliance & red-teaming (2026 supplement)

**Tutor's framing:** Regulated enterprises need checklists, not slide decks.

**EU AI Act / NIST AI RMF (operational):** Document model purpose, data sources, human oversight path, and incident response for harmful outputs. High-risk use cases require conformity assessments.

**Red-team automation:** Run scheduled prompt injection suites (garak, custom adversarial sets) in CI staging — block deploy on critical failures.

**Model cards:** For each deployed model/prompt version, publish: intended use, limitations, eval scores on golden set, last updated date.

**Next:** [Chapter 23 — Performance & Cost Optimization →](23_performance_cost.md)

---

<!-- gap-section-2026 -->

## 22.8 Compliance & red-teaming (2026 supplement)

**Tutor's framing:** Regulated enterprises need checklists, not slide decks.

**EU AI Act / NIST AI RMF (operational):** Document model purpose, data sources, human oversight path, and incident response for harmful outputs. High-risk use cases require conformity assessments.

**Red-team automation:** Run scheduled prompt injection suites (garak, custom adversarial sets) in CI staging — block deploy on critical failures.

**Model cards:** For each deployed model/prompt version, publish: intended use, limitations, eval scores on golden set, last updated date.

**Next:** [Chapter 23 — Performance & Cost Optimization →](23_performance_cost.md)

---


**Next:** [Chapter 23 — Performance & Cost Optimization →](23_performance_cost.md)
