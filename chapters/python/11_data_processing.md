# Chapter 11: Structured & Unstructured Data Processing

> **Your tutor's note:** Garbage in, garbage out. RAG quality starts with data: clean PDFs, structured tables, and proper chunk metadata. Data engineers and AI engineers overlap here.

---

## What you'll learn in this chapter

| Section | Topic | Why it matters |
|---------|-------|----------------|
| §11.1 | Structured Data (Tables, CSV, SQL) | Structured data (CSV, SQL) feeds analytics and text-to-SQL agents — know how LLMs query your databases safely. |
| §11.2 | Pandas — Core Operations for Data Engineers | Pandas is the workhorse for tabular prep — filtering, grouping, and joining before embedding or analysis. |
| §11.3 | Unstructured Data (PDFs, Images, Audio) | Unstructured data (PDF, images, audio) needs specialized loaders — OCR, transcription, and layout parsing. |
| §11.4 | Statistical Analysis | Statistical analysis validates data quality and model outputs — don't skip descriptive stats on your eval sets. |
| §11.5 | Big Data Processing — Apache Spark | Spark scales data processing to millions of documents — when your laptop can't index the corpus anymore. |
| §11.6 | Data Processing for RAG Pipelines | The RAG data pipeline: ingest → clean → chunk → metadata → embed. |

**Prerequisites:** Chapters 1 and 3. **Golden RAG lab path:** study this chapter *before* Chapter 5 (ingest → chunk → index). Ch 5 assumes you understand clean ingestion; garbage in, garbage out.




**In production today:** Enterprise RAG ingests PDFs, wikis, databases, and tickets. Text-to-SQL, layout-aware PDF parsing, and Spark pipelines for large corpora are everyday tasks in 2026 AI teams.

**Checkpoint:** Parse a PDF to text with metadata, run a Pandas aggregation, and wire output into a chunking pipeline.

---

## 11.1 Structured Data (Tables, CSV, SQL)

**Tutor's framing:** Structured data (CSV, SQL) feeds analytics and text-to-SQL agents — know how LLMs query your databases safely.

### Text-to-SQL — Let the LLM Query Your Database

```python
from langchain_community.utilities import SQLDatabase
from langchain_openai import ChatOpenAI
from langchain.chains import create_sql_query_chain  # LangChain 0.3+: or use create_sql_agent toolkit
from langchain_core.prompts import ChatPromptTemplate

# SQLDatabase: wrapper that connects to a DB and can expose its schema to the LLM
# from_uri: accepts any SQLAlchemy connection string (SQLite, PostgreSQL, MySQL, etc.)
db = SQLDatabase.from_uri("sqlite:// /sales.db")
# get_table_info() returns the CREATE TABLE statements for all tables
# LangChain injects this into the LLM prompt so it knows your schema
print(db.get_table_info())

# temperature=0: SQL generation must be deterministic (no creative variations)
llm = ChatOpenAI(model="gpt-4o", temperature=0)

# create_sql_query_chain: builds a chain that:
# 1. Injects the database schema into the prompt
# 2. Asks the LLM to write a SQL SELECT query
# 3. Returns the raw SQL string (does NOT execute it yet)
chain = create_sql_query_chain(llm, db)
sql_query = chain.invoke({"question": "What were total sales in Q4 2024?"})
print(f"Generated SQL: {sql_query}")
# LLM sees schema and generates: SELECT SUM(amount) FROM sales WHERE quarter = 'Q4' AND year = 2024

# db.run() executes the SQL and returns results as a string
result = db.run(sql_query)
print(f"Result: {result}")
# → [(245000.0,)]  — note: returns a string representation of tuples

# Full pipeline: question → SQL → execute → natural language answer
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

answer_prompt = ChatPromptTemplate.from_template("""
Given this SQL query: {query}
And this result: {result}
Question: {question}

Provide a concise, natural language answer:
""")

# RunnablePassthrough.assign(): adds new keys to the dict while keeping existing ones
# 1. First .assign(query=chain): runs chain and adds "query" key to the dict
# 2. Second .assign(result=...): takes the "query" from step 1, executes it, adds "result"
# Result dict: {"question": "...", "query": "SELECT...", "result": "[(245000.0,)]"}
full_chain = (
    RunnablePassthrough.assign(query=chain).assign(
        result=lambda x: db.run(x["query"])   # Execute the generated SQL
    )
    | answer_prompt   # Fill in {question}, {query}, {result} in the template
    | llm
    | StrOutputParser()
)

answer = full_chain.invoke({"question": "Which region had the highest sales in 2024?"})
# → "The AMERICAS region had the highest sales in 2024 with $7.2M in revenue."

```

### Safe SQL generation (prevent injection)

```python
from langchain_community.utilities import SQLDatabase
from sqlalchemy import text

def safe_text_to_sql(question: str, db: SQLDatabase, allowed_tables: list[str]) -> str:
    """Generate SQL but validate it before execution."""
    sql = chain.invoke({"question": question})
    
    # Validate: only allow SELECT, only allowed tables
    sql_upper = sql.strip().upper()
    
    if not sql_upper.startswith("SELECT"):
        raise ValueError(f"Only SELECT queries allowed. Got: {sql[:50]}")
    
    for dangerous_keyword in ["DROP", "DELETE", "UPDATE", "INSERT", "ALTER", "CREATE"]:
        if dangerous_keyword in sql_upper:
            raise ValueError(f"Dangerous keyword detected: {dangerous_keyword}")
    
    for table in extract_table_names(sql):
        if table.lower() not in [t.lower() for t in allowed_tables]:
            raise ValueError(f"Access denied to table: {table}")
    
    return sql

```

### Pandas + LLM for Data Analysis

```python
import pandas as pd
from langchain_experimental.agents import create_pandas_dataframe_agent
from langchain_openai import ChatOpenAI

df = pd.read_csv("sales_data.csv")
print(df.head())
print(df.dtypes)
print(df.describe())

agent = create_pandas_dataframe_agent(
    ChatOpenAI(model="gpt-4o", temperature=0),
    df,
    verbose=True,               # Show LLM's reasoning
    allow_dangerous_code=True,  # Required to execute generated code
    agent_type="tool-calling"
)

# Natural language → Pandas operations → results
agent.invoke({"input": "What's the average revenue by region? Which region is growing fastest?"})
agent.invoke({"input": "Show me the top 5 customers by lifetime value"})
agent.invoke({"input": "Are there any suspicious outliers in the transaction amounts?"})

```

---

## 11.2 Pandas — Core Operations for Data Engineers

**Tutor's framing:** Pandas is the workhorse for tabular prep — filtering, grouping, and joining before embedding or analysis.

### Data loading and inspection

```python
import pandas as pd
import numpy as np

# ── Data Loading ──────────────────────────────────────────────────────────────
df = pd.read_csv("customer_data.csv")
df_excel = pd.read_excel("report.xlsx", sheet_name="Q4")   # Read specific sheet
df_json = pd.read_json("logs.json", lines=True)  # lines=True for JSONL (one JSON object per line)
df_parquet = pd.read_parquet("data.parquet")  # Columnar format: 10x faster than CSV for analytics

# ── First-pass inspection (always do this on a new dataset) ───────────────────
print(df.shape)           # (10000, 15) → 10,000 rows × 15 columns
print(df.dtypes)          # Shows type of each column (int64, float64, object, datetime64)
print(df.info())          # Summary: types + null counts + memory usage — one shot overview
print(df.describe())      # Statistical summary: count, mean, std, min, 25%, median, 75%, max
print(df.head(3))         # First 3 rows — quick visual check of data format
print(df.isnull().sum())  # Number of null/NaN values per column
# If a column has 8000 nulls out of 10000 rows → probably shouldn't be used as a feature

# random_state=42: reproducible random sample (same seed = same sample every run)
# Useful for EDA: work on 100 rows before processing all 10K
sample = df.sample(n=100, random_state=42)

```

### Data cleaning — production patterns

```python
# Missing values — different strategies for different column types
# .fillna() replaces NaN with the specified value
# inplace=True modifies the DataFrame in place (no need to reassign)
df['age'].fillna(df['age'].median(), inplace=True)  # median() more robust than mean for skewed data
df['category'].fillna('Unknown', inplace=True)       # String sentinel: "Unknown" is a valid category
df['email'].fillna(method='ffill', inplace=True)     # Forward fill: use last valid value
                                                      # (good for time-ordered data)
# Drop rows where REQUIRED fields are missing — these rows can't be used
df.dropna(subset=['customer_id', 'transaction_date'])

# Remove duplicates based on a COMBINATION of fields (not just one)
before = len(df)
# keep='last': if duplicates exist, keep the most recent occurrence
# subset=['customer_id', 'transaction_id']: two rows are duplicates if BOTH fields match
df.drop_duplicates(subset=['customer_id', 'transaction_id'], keep='last', inplace=True)
print(f"Removed {before - len(df)} duplicates")

# Fix data types — raw CSV data is often all strings
# errors='coerce': invalid dates become NaT (Not a Time) instead of raising an error
df['signup_date'] = pd.to_datetime(df['signup_date'], errors='coerce')
# Keep only digit characters: "  +1 (555) 123-4567" → "15551234567"
df['phone'] = df['phone'].astype(str).str.replace(r'\D', '', regex=True)
# Remove currency symbols and commas: "$1,234.56" → 1234.56 (float)
df['revenue'] = pd.to_numeric(
    df['revenue'].str.replace('$', '').str.replace(',', ''),
    errors='coerce'   # "$N/A" → NaN instead of crash
)

# Standardize text for consistent matching
df['country'] = df['country'].str.strip().str.upper()   # "  usa " → "USA"
df['email'] = df['email'].str.strip().str.lower()        # "  Admin@CORP.COM  " → "admin@corp.com"

# IQR (Interquartile Range) outlier detection — statistical method
def remove_outliers(df: pd.DataFrame, column: str, threshold: float = 1.5) -> pd.DataFrame:
    Q1 = df[column].quantile(0.25)   # 25th percentile
    Q3 = df[column].quantile(0.75)   # 75th percentile
    IQR = Q3 - Q1                     # Spread of the middle 50% of data
    # Any value more than threshold × IQR outside the box is an outlier
    # threshold=1.5 is the standard Tukey's fences definition
    lower = Q1 - threshold * IQR
    upper = Q3 + threshold * IQR
    # Boolean mask: True for rows within bounds, False for outliers
    mask = (df[column] >= lower) & (df[column] <= upper)
    removed = (~mask).sum()   # ~ inverts the mask; .sum() counts True values
    print(f"Removed {removed} outliers from '{column}' (kept {mask.sum()})")
    return df[mask]   # Filter: keep only rows where mask is True

df_clean = remove_outliers(df, 'transaction_amount')

```

### Feature engineering

```python
# Date features — ML models can't directly use dates; extract numeric features
df['signup_date'] = pd.to_datetime(df['signup_date'])
df['signup_year']        = df['signup_date'].dt.year           # 2023, 2024...
df['signup_month']       = df['signup_date'].dt.month          # 1-12 (Jan=1)
df['signup_day_of_week'] = df['signup_date'].dt.dayofweek      # 0=Monday, 6=Sunday
# .isin([5, 6]): True if value is 5 (Saturday) OR 6 (Sunday)
# .astype(int): convert boolean → 0/1 integer (ML-friendly)
df['is_weekend_signup']  = df['signup_day_of_week'].isin([5, 6]).astype(int)
# Time since signup: subtract each signup date from today → timedelta → extract days
df['days_since_signup']  = (pd.Timestamp.now() - df['signup_date']).dt.days

# Derived features — compute new meaningful columns from existing ones
# .replace(0, np.nan): avoid division by zero (0 orders → NaN, not Infinity)
df['revenue_per_order'] = df['total_revenue'] / df['order_count'].replace(0, np.nan)
# .clip(lower=1): cap order_count at minimum 1 → safer than replace for division
df['avg_order_value']   = df['total_revenue'] / df['order_count'].clip(lower=1)
# Create binary flag: 1 if customer is in the top 10% by revenue, 0 otherwise
# quantile(0.9): the value at the 90th percentile
df['is_high_value'] = (df['total_revenue'] > df['total_revenue'].quantile(0.9)).astype(int)

# Ordinal encoding — for ordered categories (bronze < silver < gold < platinum)
# .map() replaces each value using the dict: "bronze" → 1, "gold" → 3, etc.
df['tier_encoded'] = df['customer_tier'].map({'bronze': 1, 'silver': 2, 'gold': 3, 'platinum': 4})

# One-hot encoding — for unordered categories where values aren't naturally ranked
# pd.get_dummies: creates a new column for each unique value, 1 if category matches
# prefix='tier': columns named tier_bronze, tier_silver, tier_gold, tier_platinum
tier_dummies = pd.get_dummies(df['customer_tier'], prefix='tier')
# axis=1: concatenate columns (not rows)
df = pd.concat([df, tier_dummies], axis=1)

```

### Groupby and aggregation — the power of Pandas

```python
# Simple aggregation: group rows by a column, then compute stats
# agg() accepts list of function names or custom functions
revenue_by_region = df.groupby('region')['revenue'].agg(['sum', 'mean', 'count'])
print(revenue_by_region.sort_values('sum', ascending=False))

# Multi-level groupby: group by TWO columns simultaneously
# pd.Grouper(key='date', freq='M'): group by date column, rounded to month
# Combined: "for each (region, month) pair, compute these aggregations"
monthly_by_region = df.groupby(['region', pd.Grouper(key='date', freq='M')]).agg({
    'revenue':     'sum',         # Total revenue per region per month
    'orders':      'count',       # Number of orders
    'customer_id': 'nunique'      # Unique customers (not total orders) — avoids double-counting
}).reset_index()   # reset_index() converts groupby index → regular columns

# Window functions: compute values relative to other rows in the same group
# Must sort first! cumsum/shift order depends on row order
df = df.sort_values(['customer_id', 'date'])

# cumsum(): running total per customer — resets for each new customer_id
df['running_total'] = df.groupby('customer_id')['revenue'].cumsum()

# shift(1): get the PREVIOUS row's value per customer (within the same group)
# First order per customer gets NaN (no previous order)
df['prev_order_revenue'] = df.groupby('customer_id')['revenue'].shift(1)

# Percentage change: (current - previous) / previous
df['revenue_growth'] = (df['revenue'] - df['prev_order_revenue']) / df['prev_order_revenue']

# Pivot table: rows = regions, columns = product categories, values = sum of revenue
# Like a SQL GROUP BY + PIVOT
pivot = df.pivot_table(
    values='revenue',          # Cell values = sum of this column
    index='region',            # Rows = unique values in 'region'
    columns='product_category',# Columns = unique product categories
    aggfunc='sum',             # Aggregate with sum (how to combine multiple rows)
    fill_value=0,              # Replace NaN (no sales in that combo) with 0
    margins=True,              # Add a "Total" row and column (grand totals)
    margins_name='Total'
)

# Apply a custom function to each group: .apply() for complex per-group logic
def cohort_analysis(group):
    # 'group' is a DataFrame containing all rows for ONE customer_id
    first_purchase = group['date'].min()   # Earliest order date
    return pd.Series({
        'first_purchase': first_purchase,
        'total_revenue': group['revenue'].sum(),
        # .diff() = difference between consecutive rows; .dt.days = in days; .mean() = average gap
        'avg_days_between_orders': group['date'].diff().dt.days.mean(),
        'is_repeat_customer': len(group) > 1   # True if customer made more than 1 order
    })

# .apply() runs cohort_analysis once for each unique customer_id
# reset_index() converts customer_id from index back to a regular column
cohort_stats = df.groupby('customer_id').apply(cohort_analysis).reset_index()

```

### High-performance Pandas patterns

```python
# ❌ SLOW: apply() with a Python function — iterates row-by-row in Python interpreter
# Each call to calculate_risk() is a Python function call (slow!)
df['risk_score'] = df.apply(lambda row: calculate_risk(row['age'], row['income']), axis=1)
# This runs ~10-100x slower than vectorized operations for large DataFrames

# ✅ FAST: np.where() — vectorized conditional (runs in C, not Python)
# np.where(condition, value_if_true, value_if_false)
# Nested: if age > 65 → 0.30 rate, elif age > 40 → 0.15 rate, else → 0.05 rate
# ALL rows are computed simultaneously (not one at a time)
df['risk_score'] = np.where(
    df['age'] > 65, df['income'] * 0.3,         # True branch
    np.where(df['age'] > 40, df['income'] * 0.15, df['income'] * 0.05)  # False branch (nested)
)

# ❌ SLOW: Python for loop with iterrows()
# iterrows() creates a new Series object for each row (massive overhead)
results = []
for _, row in df.iterrows():
    results.append(row['revenue'] * 1.1)

# ✅ FAST: Vectorized arithmetic — operates on the entire column at once (like numpy)
# This is 100-1000x faster than the loop above
results = df['revenue'] * 1.1

# For unavoidable row iteration: itertuples() is 10x faster than iterrows()
# It returns named tuples (not Series), so access is attribute-style: row.customer_id
for row in df.itertuples(index=False):
    process(row.customer_id, row.revenue)  # namedtuple attribute access (faster than dict)

# Memory optimization — reduce dtype sizes when the data fits in smaller types
# Pandas default int = int64 (8 bytes per value); int8 = 1 byte per value
# Age 0-127 fits in int8: saves 7x memory
df['age'] = df['age'].astype('int8')

# 'category' dtype: stores unique strings once and uses integer codes internally
# For a column with 5 unique categories repeated 1M times: saves ~8x vs object/string
df['category'] = df['category'].astype('category')

# float32 = 4 bytes instead of float64 = 8 bytes (half the memory, slight precision loss)
df['revenue'] = df['revenue'].astype('float32')

# .memory_usage(deep=True) measures actual memory of all columns
# 1024**2 = 1 megabyte (convert bytes → MB)
print(f"Memory reduced: {df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")

```

---

## 11.3 Unstructured Data (PDFs, Images, Audio)

**Tutor's framing:** Unstructured data (PDF, images, audio) needs specialized loaders — OCR, transcription, and layout parsing.

```python
from openai import OpenAI
import base64

client = OpenAI()

# PDF processing
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("annual_report.pdf")
pages = loader.load()
print(f"Loaded {len(pages)} pages")
print(pages[0].metadata)  # {'source': '...', 'page': 0}

# OCR for scanned documents
from langchain_community.document_loaders import UnstructuredFileLoader

loader = UnstructuredFileLoader(
    "scanned_contract.pdf",
    strategy="hi_res",         # Best quality OCR (slower)
    extract_images_in_pdf=True # Extract embedded images too
)
docs = loader.load()

# Image understanding with GPT-4o Vision
def analyze_image(image_path: str, instruction: str = "Describe this image in detail.") -> str:
    """Send an image to GPT-4o and get an analysis."""
    with open(image_path, "rb") as f:
        img_b64 = base64.b64encode(f.read()).decode()
    
    ext = image_path.split('.')[-1].lower()
    mime = {"jpg": "jpeg", "jpeg": "jpeg", "png": "png", "gif": "gif", "webp": "webp"}.get(ext, "jpeg")
    
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": instruction},
                {"type": "image_url", "image_url": {
                    "url": f"data:image/{mime};base64,{img_b64}",
                    "detail": "high"  # "low" for speed, "high" for detail
                }}
            ]
        }],
        max_tokens=1000
    )
    return response.choices[0].message.content

# Extract data from charts
chart_data = analyze_image(
    "q4_revenue_chart.png",
    "Extract all data points from this bar chart. Return as JSON with keys: labels, values, title."
)

# Audio transcription with timestamps
def transcribe_audio(audio_path: str, language: str = "en") -> dict:
    """Transcribe audio with word-level timestamps."""
    with open(audio_path, "rb") as audio_file:
        transcript = client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_file,
            response_format="verbose_json",
            timestamp_granularities=["word", "segment"],
            language=language
        )
    
    return {
        "full_text": transcript.text,
        "segments": [
            {
                "text": seg.text,
                "start": seg.start,
                "end": seg.end
            }
            for seg in transcript.segments
        ],
        "word_timestamps": [
            {"word": w.word, "start": w.start, "end": w.end}
            for w in transcript.words
        ] if hasattr(transcript, 'words') else []
    }

# Transcribe a meeting recording
meeting = transcribe_audio("team_standup.mp3")
print(f"Meeting transcript ({len(meeting['full_text'])} chars):")
print(meeting['full_text'][:500])

# Then summarize with LLM
summary = client.chat.completions.create(
    model="gpt-4o",
    messages=[{
        "role": "system",
        "content": "You are a meeting assistant. Summarize this transcript with: key decisions, action items, and participants."
    }, {
        "role": "user",
        "content": meeting["full_text"]
    }]
).choices[0].message.content

```

---

## 11.4 Statistical Analysis

**Tutor's framing:** Statistical analysis validates data quality and model outputs — don't skip descriptive stats on your eval sets.

```python
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
import numpy as np

# A/B Test — is there a significant difference between groups?
control = df[df['variant'] == 'A']['conversion_rate']
treatment = df[df['variant'] == 'B']['conversion_rate']

# Check assumptions first
stat, p_normality = stats.shapiro(control[:50])  # Shapiro-Wilk normality test

if p_normality > 0.05:  # Normal distribution
    t_stat, p_value = stats.ttest_ind(control, treatment)
    test_name = "Student's t-test"
else:  # Non-normal
    t_stat, p_value = stats.mannwhitneyu(control, treatment, alternative='two-sided')
    test_name = "Mann-Whitney U test"

print(f"{test_name}: statistic={t_stat:.4f}, p-value={p_value:.4f}")

if p_value < 0.05:
    effect = (treatment.mean() - control.mean()) / control.std()
    print(f"Statistically significant! Effect size (Cohen's d): {effect:.2f}")
    print(f"Practical significance: {(treatment.mean() - control.mean()) / control.mean():.1%} improvement")
else:
    # Calculate statistical power / required sample size
    from statsmodels.stats.power import TTestIndPower
    analysis = TTestIndPower()
    required_n = analysis.solve_power(
        effect_size=0.2,   # Minimum detectable effect
        power=0.8,         # 80% power
        alpha=0.05
    )
    print(f"No significant difference. Need {int(required_n)} samples per group for 80% power.")

# Correlation analysis
corr_matrix = df[['revenue', 'sessions', 'satisfaction_score', 'tenure_months']].corr()
print("\nCorrelation matrix:")
print(corr_matrix)

# Identify strong correlations
strong_corrs = []
for col1 in corr_matrix.columns:
    for col2 in corr_matrix.columns:
        if col1 < col2:  # Avoid duplicates
            corr = corr_matrix.loc[col1, col2]
            if abs(corr) > 0.7:
                strong_corrs.append((col1, col2, corr))
                print(f"Strong correlation: {col1} ↔ {col2}: {corr:.3f}")

# Multiple regression
features = ['sessions', 'satisfaction_score', 'tenure_months', 'plan_tier_encoded']
X = df[features].dropna()
y = df.loc[X.index, 'revenue']

# Standardize features (important for regression interpretation)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = LinearRegression().fit(X_scaled, y)
print(f"\nR² score: {model.score(X_scaled, y):.3f}")
print("Feature importance (standardized coefficients):")
for feature, coef in sorted(zip(features, model.coef_), key=lambda x: abs(x[1]), reverse=True):
    print(f"  {feature}: {coef:.3f}")

```

---

## 11.5 Big Data Processing — Apache Spark

**Tutor's framing:** Spark scales data processing to millions of documents — when your laptop can't index the corpus anymore.

### When to use Spark vs. Pandas

```
Pandas: fits in RAM (< 16GB) → use it, it's faster to develop and run
Spark: data > RAM, or parallel processing needed → use Spark
```

```python
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, avg, count, sum as psum, when, datediff, current_date
from pyspark.sql.window import Window

# SparkSession: the entry point to all Spark functionality
# .builder pattern: configure then create
spark = SparkSession.builder \
    .appName("CustomerAnalysis") \
    .config("spark.executor.memory", "4g") \   # Memory per executor node
    .config("spark.sql.adaptive.enabled", "true") \  # AQE: auto-adjusts parallelism at runtime
    .getOrCreate()   # Create new or return existing session (safe to call multiple times)

# Spark can read from many sources — same API, different paths
df = spark.read.parquet("s3:// bucket/data/")   # S3 parquet (columnar — fastest for analytics)
df = spark.read.jdbc(                           # JDBC: any relational DB
    "jdbc:postgresql:// ...", "customers",
    properties={"user": "...", "password": "..."}
)
df = spark.read.csv("data/*.csv", header=True, inferSchema=True)  # Glob: reads ALL matching files

# LAZY EVALUATION: these transformations do NOT execute — they build a DAG (plan)
# Spark optimizes the ENTIRE plan before executing a single byte of computation
# Benefits: filter pushdown (read only needed rows from S3), join reordering, etc.
result = (df
    .filter(col("year") == 2024)    # col() creates a column reference expression
    .filter(col("status") == "active")
    .groupBy("region", "product_category")   # Group by multiple columns
    .agg(
        psum("revenue").alias("total_revenue"),   # alias() renames the output column
        avg("revenue").alias("avg_revenue"),
        count("*").alias("transaction_count"),
        # when(condition, value).otherwise(fallback): conditional column expression
        # when(churned==True, 1).otherwise(0): 1 for churned, 0 for retained → avg = churn rate
        avg(when(col("churned") == True, 1).otherwise(0)).alias("churn_rate")
    )
    .orderBy(col("total_revenue").desc())   # .desc() = descending order
)

# ACTIONS trigger actual execution (everything above was just planning):
# show(), collect(), count(), write, toPandas() are all actions
result.show(10)   # Execute and print first 10 rows to stdout
result.write.parquet("s3:// bucket/results/", mode="overwrite")  # Write to S3

# Window functions — like SQL "OVER (PARTITION BY customer_id ORDER BY date)"
# Window defines the "window" (group) each row computes over
window = Window.partitionBy("customer_id").orderBy("transaction_date")
df = df.withColumn("running_revenue", psum("revenue").over(window))     # Cumulative sum per customer
df = df.withColumn("transaction_number", count("*").over(window))       # Row number within customer
df = df.withColumn("days_since_first", datediff(col("transaction_date"), current_date()))

# .cache(): materialize this DataFrame in memory across all executors
# Use before multiple actions on the same DataFrame (avoids re-reading from disk)
# Only cache if the DataFrame is used more than once!
df.cache()

# .toPandas(): collect from all executors → single Pandas DataFrame on the driver
# Only do this for SMALL results (summary tables, aggregations) — never for raw 1B rows
final_df = result.toPandas()

```

### Spark ML — train a model on big data

```python
from pyspark.ml.feature import VectorAssembler, StringIndexer, OneHotEncoder
from pyspark.ml.classification import RandomForestClassifier, LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml import Pipeline

# Feature preparation
indexer = StringIndexer(inputCol="region", outputCol="region_idx")
encoder = OneHotEncoder(inputCol="region_idx", outputCol="region_vec")
assembler = VectorAssembler(
    inputCols=["age", "income", "sessions", "region_vec"],
    outputCol="features"
)

# Model
rf = RandomForestClassifier(
    featuresCol="features",
    labelCol="churned",
    numTrees=100,
    maxDepth=5
)

# Pipeline — ensures same transformations in train and test
pipeline = Pipeline(stages=[indexer, encoder, assembler, rf])

# Train/test split
train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)

model = pipeline.fit(train_df)
predictions = model.transform(test_df)

# Evaluate
evaluator = BinaryClassificationEvaluator(labelCol="churned", metricName="areaUnderROC")
auc = evaluator.evaluate(predictions)
print(f"AUC: {auc:.4f}")

# Feature importance
rf_model = model.stages[-1]  # Get the RF model from the pipeline
feature_names = ["age", "income", "sessions", "region_vec"]
importances = list(zip(feature_names, rf_model.featureImportances.toArray()))
print(sorted(importances, key=lambda x: x[1], reverse=True))

```

### Data Size Decision Guide

| Tool | Data Size | Setup | Use Case |
|---|---|---|---|
| **Pandas** | < 16 GB (fits in memory) | pip install | Analysis, prototyping, ETL for small data |
| **Polars** | < 256 GB | pip install | Pandas but 10-100× faster (Rust-based) |
| **Dask** | 16 GB – 1 TB | pip install | Pandas-like API, parallel on single machine |
| **Spark** | 10 GB – PB | Cluster setup | Distributed ETL, large-scale ML, data lakes |
| **Hadoop (HDFS)** | PB+ | Complex | File system for Spark/Hive to run on top of |

---

## 11.6 Data Processing for RAG Pipelines

**Tutor's framing:** The RAG data pipeline: ingest → clean → chunk → metadata → embed. This connects directly to Chapter 5.

```python
import pandas as pd
from langchain_community.document_loaders import DataFrameLoader

# Converting structured data to RAG documents
def dataframe_to_rag_documents(df: pd.DataFrame, content_columns: list[str], metadata_columns: list[str]):
    """Convert a dataframe to LangChain documents for RAG indexing."""
    documents = []
    for _, row in df.iterrows():
        # Combine content columns into readable text
        content = " | ".join(
            f"{col}: {row[col]}" for col in content_columns if pd.notna(row[col])
        )
        metadata = {col: row[col] for col in metadata_columns if pd.notna(row[col])}
        documents.append({"content": content, "metadata": metadata})
    return documents

# Example: Product catalog → searchable knowledge base
products_df = pd.read_csv("products.csv")
docs = dataframe_to_rag_documents(
    products_df,
    content_columns=["product_name", "description", "category", "features", "price"],
    metadata_columns=["sku", "category", "price", "in_stock"]
)

# Now index these in your vector store
# retriever = build_retriever(docs)
# "Find wireless headphones under $100" → searches product descriptions semantically

```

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


<!-- gap-section-2026 -->

## 11.7 Production ingestion pipeline (2026 supplement)

**Tutor's framing:** RAG quality is won or lost before embedding.

**Layout-aware PDF parsing:** Use Unstructured, Docling, or LlamaParse instead of raw `PyPDFLoader` for tables, multi-column layouts, and scanned docs.

```python
# Example: Unstructured partition (conceptual)
from unstructured.partition.auto import partition
elements = partition(filename="report.pdf")
texts = [el.text for el in elements if el.text.strip()]

```

**PII redaction before embedding:** Run Microsoft Presidio, AWS Comprehend, or regex + NER to redact SSN/email from chunks — especially for HR/legal corpora.

**Incremental ingestion:** Store `content_hash` + `source_updated_at` per document; on change, delete old chunk IDs and re-embed only changed docs (see Chapter 5 §5.9).

**Next:** [Chapter 12 — UI/UX Design Patterns for AI Interfaces →](12_ui_ux_patterns.md)