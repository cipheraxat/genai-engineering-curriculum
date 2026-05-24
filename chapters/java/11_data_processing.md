# Chapter 11: Structured & Unstructured Data Processing

> **AI applications consume both structured data** (SQL, CSV, JSON) **and unstructured data** (PDFs, images, audio). You need tools for both.

---

## 11.1 Structured Data (Tables, CSV, SQL)

### Text-to-SQL — Let the LLM Query Your Database

```java
// Data Processing: Transform and prepare data for ML pipelines
// Text-to-SQL: LLM generates SQL from natural language (semantic SQL translation)
// Problem: business users want to query data without knowing SQL syntax
import dev.langchain4j.service.*;  // AiServices, @SystemMessage, @UserMessage

// Define AI service interface: LLM-backed SQL generator
// LangChain4j will auto-implement this interface with LLM-powered SQL generation
interface TextToSqlAssistant {
    // System prompt: instructs LLM on its role and how to format responses
    @SystemMessage("""
        You are a SQL expert. Given a natural language question, generate a SQL query.
        The database has these tables:
        - sales(id, amount, region, quarter, year)
        - customers(id, name, email, region)
        Return ONLY the SQL query, no explanation.
        """)
    // User provides business question in English, LLM returns executable SQL
    // Parameter is bound to the message template automatically
    String generateSql(@UserMessage String question);
}

// Create AI service: LLM-backed SQL generator
// AiServices.create generates proxy implementation that calls LLM
var sqlAssistant = AiServices.create(TextToSqlAssistant.class, chatModel);

// Ask in natural English; LLM translates to SQL
// LLM understands table schema from system message and generates correct query
String query = sqlAssistant.generateSql("What were total sales in Q4 2024?");
// → "SELECT SUM(amount) FROM sales WHERE quarter = 'Q4' AND year = 2024"

// Execute generated SQL with JDBC
// IMPORTANT: In production, always use parameterized queries to prevent SQL injection
// LLM-generated queries should be validated before execution
try (var conn = DriverManager.getConnection(jdbcUrl);  // Get database connection
     var stmt = conn.createStatement();  // Create SQL statement executor
     var rs = stmt.executeQuery(query)) {  // Execute query and get result set
    // Process result set: iterate through rows of results
    while (rs.next()) {
        System.out.println(rs.getString(1));  // Get first column from current row
    }
}
```

### Tablesaw — Java's Data Analysis Library (Pandas Equivalent)

```java
// Data Processing: Transform and prepare data for ML pipelines
// Tablesaw: Java equivalent of Python pandas for data analysis and transformation
// Enables data manipulation without leaving Java ecosystem
import tech.tablesaw.api.*;  // Table, Column classes for tabular data
import tech.tablesaw.aggregate.AggregateFunctions;  // Aggregation functions: mean, sum, count, etc.

// Read CSV into Tablesaw Table (in-memory data frame, like pandas DataFrame)
// Automatically infers column types (String, Double, Date, etc.)
Table df = Table.read().csv("sales_data.csv");

// Print schema: shows column names and data types (String, Double, Date, Category, etc.)
// Helps verify data loaded correctly
System.out.println(df.structure());

// Print summary statistics: computes min, max, mean, median, std dev for numeric columns
// Useful for understanding data distribution and identifying outliers
System.out.println(df.summary());

// Group by region and calculate mean revenue for each region
// SQL equivalent: SELECT region, AVG(revenue) FROM sales GROUP BY region
// Pandas equivalent: df.groupby('region')['revenue'].mean()
Table avgByRegion = df.summarize("revenue", AggregateFunctions.mean)  // Calculate mean of revenue column
    .by("region");  // Group by region column

// Display results formatted as table (pretty-print)
// Shows region and mean revenue for each region
System.out.println(avgByRegion.print());
```

---

## 11.2 Unstructured Data (PDFs, Images, Audio)

```java
// Data Processing: Transform and prepare data for ML pipelines
// Extract text from PDF documents

// Method 1: Apache PDFBox (low-level, PDF-specific)
import org.apache.pdfbox.pdmodel.PDDocument;  // PDF document model
import org.apache.pdfbox.text.PDFTextStripper;  // Text extraction utility

try (PDDocument document = PDDocument.load(new File("annual_report.pdf"))) {
    PDFTextStripper stripper = new PDFTextStripper();  // Create text extractor
    String text = stripper.getText(document);  // Extract all text from PDF
    System.out.println(text);  // Print extracted content
}

// Method 2: Apache Tika (high-level, supports multiple formats)
// More robust: handles PDFs with images, complex layouts, multiple formats (DOCX, PPTX, HTML, etc.)
import org.apache.tika.Tika;

Tika tika = new Tika();  // Initialize Tika parser
String content = tika.parseToString(new File("annual_report.pdf"));  // Auto-detect format and parse

// ===== IMAGE UNDERSTANDING WITH GPT-4O =====
// Send image to LLM for analysis (chart interpretation, OCR, scene understanding, etc.)
import dev.langchain4j.model.openai.OpenAiChatModel;  // Vision-capable model
import dev.langchain4j.data.message.*;  // Message/Content classes

// Build GPT-4o model (multimodal: text + image)
var model = OpenAiChatModel.builder()
    .apiKey(System.getenv("OPENAI_API_KEY"))
    .modelName("gpt-4o")  // Must be gpt-4o for vision capability
    .build();

// Read image file into memory as bytes, then encode as Base64 for API transmission
byte[] imageBytes = Files.readAllBytes(Path.of("chart.png"));
String base64 = Base64.getEncoder().encodeToString(imageBytes);  // Encode to Base64 string

// Create message combining text question + image
var response = model.generate(List.of(
    UserMessage.from(
        TextContent.from("Describe this chart and extract key data points."),  // Text prompt
        ImageContent.from(base64, "image/png")  // Base64 image + MIME type
    )
));

// Print LLM's analysis of the image
System.out.println(response.content().text());
```

---

## 11.3 Data Science & Statistical Analysis

### Data Cleaning & Processing with Tablesaw

```java
// Data Processing: Transform and prepare data for ML pipelines
// Data cleaning and feature engineering with Tablesaw
import tech.tablesaw.api.*;  // Table and column types
import tech.tablesaw.selection.Selection;  // Boolean selection for filtering

// Load CSV data
Table df = Table.read().csv("customer_data.csv");

// INSPECT: understand data structure, types, and completeness
System.out.println(df.structure());  // Print schema: columns and data types
System.out.println(df.summary());  // Print summary statistics (min, max, mean, etc.)
System.out.println(df.missingValueCounts());  // Count null values per column

// HANDLE MISSING VALUES: fill NaN with median (common imputation strategy)
DoubleColumn age = df.doubleColumn("age");  // Extract age column
double median = age.median();  // Calculate median value
age.setMissingTo(median);  // Replace all null values with median

// REMOVE DUPLICATES: keep only first occurrence of each unique row
df = df.dropDuplicateRows();

// FEATURE ENGINEERING: create new derived columns from existing data

// Extract year from date column: signup_year = year(signup_date)
DateColumn signupDate = df.dateColumn("signup_date");
df.addColumns(signupDate.year().setName("signup_year"));

// Create revenue-per-order metric: divide total_revenue by order_count
DoubleColumn revenue = df.doubleColumn("total_revenue");
DoubleColumn orders = df.doubleColumn("order_count");
df.addColumns(revenue.divide(orders).setName("revenue_per_order"));

// OUTLIER DETECTION using Interquartile Range (IQR) method
// Outliers defined as values < Q1-1.5*IQR or > Q3+1.5*IQR (standard statistical definition)
double q1 = revenue.percentile(25);  // 25th percentile
double q3 = revenue.percentile(75);  // 75th percentile
double iqr = q3 - q1;  // Interquartile range

// Create boolean selection: rows where revenue is within acceptable range
Selection inRange = revenue.isGreaterThanOrEqualTo(q1 - 1.5 * iqr)
    .and(revenue.isLessThanOrEqualTo(q3 + 1.5 * iqr));

// Filter to keep only non-outlier rows
Table dfClean = df.where(inRange);
```

### Statistical Techniques

```java
// Data Processing: Transform and prepare data for ML pipelines
// Statistical analysis: hypothesis testing, correlation, regression
import org.apache.commons.math3.stat.inference.TTest;  // T-test for comparing groups
import org.apache.commons.math3.stat.correlation.PearsonsCorrelation;  // Correlation analysis
import smile.regression.OLS;  // Ordinary Least Squares linear regression

// ===== HYPOTHESIS TESTING: A/B Test Analysis =====
// Extract conversion rates for two variants (A and B control/treatment groups)
double[] groupA = df.where(df.stringColumn("variant").isEqualTo("A"))
    .doubleColumn("conversion_rate").asDoubleArray();  // Array of conversion rates for variant A
double[] groupB = df.where(df.stringColumn("variant").isEqualTo("B"))
    .doubleColumn("conversion_rate").asDoubleArray();  // Array for variant B

// Perform independent samples t-test: tests if two groups have different means
TTest tTest = new TTest();
double pValue = tTest.tTest(groupA, groupB);  // Returns p-value
System.out.printf("p-value: %.4f%n", pValue);

// Interpret result: p < 0.05 usually indicates statistical significance
if (pValue < 0.05) System.out.println("Statistically significant difference!");

// ===== CORRELATION ANALYSIS: Relationship between variables =====
var corr = new PearsonsCorrelation();
// Calculate Pearson correlation coefficient between revenue and visits
// Range: -1 (perfect negative), 0 (no relation), +1 (perfect positive)
double r = corr.correlation(
    df.doubleColumn("revenue").asDoubleArray(),
    df.doubleColumn("visits").asDoubleArray());
System.out.printf("Correlation (revenue vs visits): %.3f%n", r);  // Example: 0.847

// ===== LINEAR REGRESSION: Predict purchase amount from features =====
// Prepare feature matrix: [visits, time_on_site, pages_viewed]
double[][] X = df.as().doubleMatrix("visits", "time_on_site", "pages_viewed");
// Target variable: purchase_amount to predict
double[] y = df.doubleColumn("purchase_amount").asDoubleArray();

// Fit OLS model: purchase_amount = b0 + b1*visits + b2*time_on_site + b3*pages_viewed
var model = OLS.fit(smile.data.formula.Formula.lhs("y"), X, y);

// R² (R-squared): goodness of fit, 0-1 scale (higher = better)
// 0.75 means model explains 75% of variance in target variable
System.out.printf("R² score: %.3f%n", model.RSquared());
```

---

## 11.4 Big Data Processing — Apache Spark (Java API)

```java
// Data Processing: Transform and prepare data for ML pipelines
// Apache Spark: distributed processing for big data (10GB - PB scale)
import org.apache.spark.sql.*;  // DataFrames and SQL
import static org.apache.spark.sql.functions.*;  // SQL functions (col, avg, count, etc.)

// Initialize Spark session: entry point for all Spark operations
// Driver program that coordinates distributed computation across cluster
SparkSession spark = SparkSession.builder()
    .appName("AIDataProcessing")  // Job name for tracking/logging
    .config("spark.executor.memory", "4g")  // Memory per executor node
    .getOrCreate();  // Reuse existing or create new session

// Read data: works with local files, HDFS, S3, GCS, databases, etc.
// Lazy loading: doesn't actually read data until action is called
Dataset<Row> df = spark.read().parquet("s3://my-bucket/customer-data/");

// Transformations: lazy operations (build execution plan, don't execute yet)
// This entire chain is not executed until an action (show/write/collect) is called
Dataset<Row> result = df
    .filter(col("year").equalTo(2024))  // WHERE clause: keep only 2024 rows
    .groupBy("region")  // GROUP BY: organize by region
    .agg(
        avg("revenue").alias("avg_revenue"),  // Average revenue per region
        count("*").alias("total_customers"),  // Count customers in region
        avg(when(col("churned").equalTo(true), 1).otherwise(0)).alias("churn_rate")  // Calculate churn %
    )
    .orderBy(col("avg_revenue").desc());  // ORDER BY: highest average revenue first

// ACTION: triggers actual computation and brings results to driver
result.show();  // Print results to console

// ACTION: write results to S3 in Parquet format (columnar, compressed storage)
result.write().parquet("s3://my-bucket/results/");

// ===== SPARK ML: DISTRIBUTED MACHINE LEARNING =====
// Train classification model on big data using distributed algorithms
import org.apache.spark.ml.feature.VectorAssembler;  // Feature transformer
import org.apache.spark.ml.classification.LogisticRegression;  // Classifier
import org.apache.spark.ml.Pipeline;  // Combine transformers and models

// Stage 1: Assemble features into single vector column for ML algorithm
VectorAssembler assembler = new VectorAssembler()
    .setInputCols(new String[]{"age", "income", "visits"})  // Input feature columns
    .setOutputCol("features");  // Creates vector: [age, income, visits]

// Stage 2: Logistic regression model for predicting churn (binary classification)
LogisticRegression lr = new LogisticRegression()
    .setFeaturesCol("features")  // Input: feature vectors from assembler
    .setLabelCol("churned");  // Target: 0=stay, 1=churn

// Create pipeline: automatically applies transformations in sequence
Pipeline pipeline = new Pipeline().setStages(new PipelineStage[]{assembler, lr});

// Fit: train model on training data (distributed across cluster)
var model = pipeline.fit(trainDf);

// Transform: apply model to test data to generate predictions
var predictions = model.transform(testDf);
```

### When to Use What

| Tool | Data Size | Use Case |
|---|---|---|
| **Tablesaw** | < 10 GB (fits in memory) | Analysis, prototyping, small datasets |
| **Spark (Java API)** | 10 GB – PB | Distributed processing, ETL, large-scale ML |
| **Hadoop (HDFS)** | PB+ storage | Distributed file system (Spark often runs on top) |
| **Apache Flink** | Streaming | Real-time data processing |

---

## Interview Questions & Answers

**Tutor's framing:** Connect these answers to 2026 production reality — compound AI systems, eval gates, and observability — not just textbook definitions.

**Q: What's the difference between `groupby` + `agg` and `pivot_table` in Pandas?**
> `groupby().agg()` is more flexible — you can apply different functions per column, chain multiple operations, and it returns a Series or DataFrame. `pivot_table()` is more concise for creating cross-tabulations (rows = one dimension, columns = another) and handles duplicates with aggregation automatically. Use `groupby` for general aggregation; use `pivot_table` when you want a 2D summary table.

**Q: How would you process a 500GB CSV file with 8GB of RAM?**
> (1) **Chunked reading**: `pd.read_csv("file.csv", chunksize=100_000)` — process chunk by chunk. (2) **Column filtering**: only load needed columns: `usecols=['id', 'revenue', 'date']`. (3) **Type optimization**: specify dtypes upfront to avoid memory bloat. (4) **Polars**: `pl.scan_csv("file.csv").filter(...)` — lazy evaluation like Spark but single-machine. (5) **Dask**: drop-in Pandas replacement that partitions the file. (6) **Spark**: if it's a recurring job, Spark on a cluster handles this trivially.

**Q: What is lazy evaluation in Spark and why does it matter?**
> In Spark, transformations (filter, groupBy, select) don't execute immediately — they build a computation plan (DAG). Only when you call an **action** (show, count, collect, write) does Spark actually run the job. This allows Spark to: (1) combine multiple operations into fewer passes over the data, (2) push filters down to the data source (read only relevant rows from Parquet), (3) determine the optimal join strategy based on table sizes. Without lazy evaluation, each transformation would require a full pass — extremely inefficient.

**Q: How would you detect and handle data drift in a production ML pipeline?**
> (1) **Statistical tests**: for each feature, compare current distribution to training distribution using KS-test (continuous) or chi-squared (categorical). Alert if p-value < 0.05. (2) **Summary statistics**: monitor mean, std, min, max per column; alert if they shift by > 2σ. (3) **Embedding drift**: for NLP features, compute average embedding distribution and monitor cosine similarity to baseline. (4) **Output drift**: monitor model prediction distribution — sudden skew means the model is seeing unfamiliar data. Tools: Evidently AI, WhyLogs, Great Expectations.

---


**Next:** [Chapter 12 — UI/UX Design Patterns for AI Interfaces →](12_ui_ux_patterns.md)
