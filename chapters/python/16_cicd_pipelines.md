# Chapter 16: CI/CD Pipelines (GitHub Actions, Jenkins, Harness)

> **Your tutor's note:** CI/CD for AI means automated tests on prompts, eval gates before deploy, and versioned data — not just lint and unit tests.

---

## What you'll learn in this chapter

| Section | Topic | Why it matters |
|---------|-------|----------------|
| §16.1 | GitHub Actions | GitHub Actions for AI repos: test, eval, build Docker, deploy — the most common CI/CD path. |
| §16.2 | Jenkins Pipelines | Jenkins pipelines for enterprise environments with on-prem GPU runners and approval gates. |
| §16.3 | Harness CI/CD | Harness and similar platforms add deployment strategies and rollback for AI services. |
| §16.4 | DVC for ML Data Versioning | DVC versions datasets and embeddings — reproducible RAG indexes require reproducible data. |
| §16.5 | Comparison | Compare CI/CD tools for AI: eval integration, secret management, and GPU runner support. |

**Prerequisites:** Chapters 7 (eval) and 15 (API). CI gates should block deploys when eval scores regress.




**In production today:** Mature AI teams run RAGAS/DeepEval in CI, version datasets with DVC, and deploy model + prompt changes through the same pipelines as application code.

**Checkpoint:** Sketch a GitHub Actions workflow that runs unit tests, eval tests, and deploys on green.

---

## 16.1 GitHub Actions

**Tutor's framing:** GitHub Actions for AI repos: test, eval, build Docker, deploy — the most common CI/CD path.

```yaml
# .github/workflows/genai-pipeline.yml
name: GenAI Pipeline

on:
  push:
    branches: [main, develop]
  pull_request:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      
      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: "3.12"
          cache: "pip"
      
      - name: Install dependencies
        run: pip install -r requirements.txt -r requirements-dev.txt
      
      - name: Lint
        run: ruff check . && mypy src/
      
      - name: Unit tests
        run: pytest tests/unit -v --cov=src --cov-report=xml
      
      - name: Integration tests (LLM)
        env:
          OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
        run: pytest tests/integration -v -m "not slow"

  eval:
    needs: test
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      
      - name: Run LLM evaluation suite
        env:
          OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
        run: |
          python -m eval.run_eval \
            --dataset eval/golden_qa.jsonl \
            --metrics faithfulness,relevancy,answer_correctness \
            --threshold 0.8
      
      - name: Upload eval results
        uses: actions/upload-artifact@v4
        with:
          name: eval-results
          path: eval/results/

  build-and-push:
    needs: [test, eval]
    runs-on: ubuntu-latest
    if: github.ref == 'refs/heads/main'
    steps:
      - uses: actions/checkout@v4
      
      - name: Login to ECR
        uses: aws-actions/amazon-ecr-login@v2
      
      - name: Build and push
        run: |
          docker build -t $ECR_REGISTRY/genai-api:${{ github.sha }} .
          docker push $ECR_REGISTRY/genai-api:${{ github.sha }}

  deploy:
    needs: build-and-push
    runs-on: ubuntu-latest
    environment: production
    steps:
      - name: Deploy to ECS
        run: |
          aws ecs update-service \
            --cluster genai-cluster \
            --service genai-api \
            --force-new-deployment
```

---

## 16.2 Jenkins Pipelines

**Tutor's framing:** Jenkins pipelines for enterprise environments with on-prem GPU runners and approval gates.

```groovy
// Jenkinsfile (Declarative Pipeline)
pipeline {
    agent any
    
    environment {
        OPENAI_API_KEY = credentials('openai-api-key')
        DOCKER_REGISTRY = 'registry.company.com'
    }
    
    stages {
        stage('Checkout') {
            steps {
                checkout scm
            }
        }
        
        stage('Test') {
            parallel {
                stage('Unit Tests') {
                    steps {
                        sh '''
                            python -m venv venv
                            . venv/bin/activate
                            pip install -r requirements.txt
                            pytest tests/unit -v --junitxml=reports/unit.xml
                        '''
                    }
                    post {
                        always {
                            junit 'reports/unit.xml'
                        }
                    }
                }
                stage('Lint') {
                    steps {
                        sh '. venv/bin/activate && ruff check .'
                    }
                }
            }
        }
        
        stage('LLM Eval') {
            steps {
                sh '''
                    . venv/bin/activate
                    python eval/run_eval.py --threshold 0.8
                '''
            }
        }
        
        stage('Build Image') {
            steps {
                script {
                    def image = docker.build("${DOCKER_REGISTRY}/genai-api:${env.BUILD_NUMBER}")
                    docker.withRegistry("https://${DOCKER_REGISTRY}", 'docker-creds') {
                        image.push()
                        image.push('latest')
                    }
                }
            }
        }
        
        stage('Deploy') {
            when { branch 'main' }
            input {
                message "Deploy to production?"
                ok "Deploy"
            }
            steps {
                sh 'kubectl set image deployment/genai-api genai-api=${DOCKER_REGISTRY}/genai-api:${BUILD_NUMBER}'
            }
        }
    }
    
    post {
        failure {
            slackSend channel: '#genai-alerts', message: "Build FAILED: ${env.JOB_NAME} #${env.BUILD_NUMBER}"
        }
    }
}
```

---

## 16.3 Harness CI/CD

**Tutor's framing:** Harness and similar platforms add deployment strategies and rollback for AI services.

Harness uses a YAML-based pipeline with built-in deployment strategies.

```yaml
# .harness/genai_pipeline.yaml
pipeline:
  name: GenAI Deploy
  identifier: genai_deploy
  stages:
    - stage:
        name: Build and Test
        type: CI
        spec:
          cloneCodebase: true
          execution:
            steps:
              - step:
                  type: Run
                  name: Install & Test
                  spec:
                    command: |
                      pip install -r requirements.txt
                      pytest tests/ -v --cov=src
              
              - step:
                  type: BuildAndPushDockerRegistry
                  name: Build Image
                  spec:
                    connectorRef: docker_connector
                    repo: genai-api
                    tags:
                      - <+pipeline.sequenceId>
                      - latest

    - stage:
        name: Deploy to Staging
        type: Deployment
        spec:
          deploymentType: Kubernetes
          service:
            serviceRef: genai_api
          environment:
            environmentRef: staging
          execution:
            steps:
              - step:
                  type: K8sRollingDeploy
                  name: Rolling Deploy
                  spec:
                    skipDryRun: false
            
            rollbackSteps:
              - step:
                  type: K8sRollingRollback
                  name: Rollback

    - stage:
        name: Deploy to Production
        type: Deployment
        spec:
          deploymentType: Kubernetes
          service:
            serviceRef: genai_api
          environment:
            environmentRef: production
          execution:
            steps:
              - step:
                  type: K8sCanaryDeploy
                  name: Canary 25%
                  spec:
                    instanceSelection:
                      type: Count
                      spec:
                        count: 1
              
              - step:
                  type: Verify
                  name: Verify Canary
                  spec:
                    type: Canary
                    monitoredService:
                      type: Default
                    spec:
                      duration: 10m
              
              - step:
                  type: K8sCanaryDelete
                  name: Delete Canary
              
              - step:
                  type: K8sRollingDeploy
                  name: Full Deploy
```

---

## 16.4 DVC for ML Data Versioning

**Tutor's framing:** DVC versions datasets and embeddings — reproducible RAG indexes require reproducible data.

```bash
# Track large datasets and model files
pip install dvc dvc-s3

dvc init
dvc remote add -d myremote s3://my-bucket/dvc-store

# Track a large dataset
dvc add data/training_corpus.jsonl
git add data/training_corpus.jsonl.dvc data/.gitignore
git commit -m "Track training corpus v1"

# Push data to remote storage
dvc push

# Pull data on another machine
dvc pull

# Switch to a different data version
git checkout v2.0
dvc checkout
```

---

## 16.5 Comparison

**Tutor's framing:** Compare CI/CD tools for AI: eval integration, secret management, and GPU runner support.

| Feature | GitHub Actions | Jenkins | Harness |
|---|---|---|---|
| **Hosting** | SaaS (GitHub) | Self-hosted (or cloud) | SaaS or self-hosted |
| **Config** | YAML | Groovy (Jenkinsfile) | YAML |
| **Strength** | Simple, GitHub-native | Flexible, huge plugin ecosystem | Advanced deploy strategies |
| **Canary deploys** | Manual setup | Plugin-based | Built-in |
| **Approval gates** | Environment protection | `input` step | Built-in governance |
| **Best for** | Open source, startups | Enterprise (existing) | Enterprise (new) |

---



<!-- interview-prep-2026 -->

## Interview Questions & Answers

**Tutor's framing:** 2026 AI teams block merges on eval regression — not only unit tests. Interviewers ask how CI differs for LLM apps.

**Q: What belongs in CI for a RAG application beyond unit tests?**
> Golden-set eval (RAGAS faithfulness, answer relevancy), prompt regression tests, embedding/index version pins, optional LLM-as-judge on sampled traces, and security scans (gitleaks for API keys in prompts/notebooks).

**Q: How do you version artifacts that must deploy together?**
> Bundle **prompt version + embedding model + index version + reranker** in one release manifest. CI fails if any component changes without re-running evals. Canary 5% traffic before full rollout.

**Q: Describe a canary deploy for a new prompt version.**
> Route 5% traffic to `prompt_v4`, compare faithfulness/latency/cost in observability (Chapter 17) for 24–48h. Auto-rollback if faithfulness drops >5% vs baseline. Full promote only after threshold pass.

**Q: How do eval gates differ from traditional test gates?**
> LLM outputs are non-deterministic — use statistical thresholds over golden sets, not exact string match. Flaky tests get retry with temperature=0; track score distributions, not single pass/fail per run.

---

<!-- gap-section-2026 -->

## 16.6 Eval gates in CI (2026 supplement)

**Tutor's framing:** AI CI fails the build when eval scores regress — not only when unit tests fail.

```yaml
# GitHub Actions — block merge if RAG quality drops
- name: Run DeepEval golden set
  run: |
    deepeval test run tests/golden_rag_tests.py --exit-on-failure
  env:
    OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
```

**Version in pipeline artifacts:** `prompt_v3.yaml`, `embedding_model=text-embedding-3-small`, `index_version=2026-05-01` — deploy all three together.

**Canary deploy:** Route 5% traffic to new prompt/model; compare faithfulness and latency in observability stack before full rollout.

**Next:** [Chapter 17 — Observability & Monitoring →](17_observability.md)