# Cognix Enterprise AI Knowledge Platform: Master Engineering Guide & Interview Playbook

> A comprehensive, production-grade guide covering **Software Development Engineering (SDE)**, **System Design & Distributed Architectures**, **Modern AI / Advanced RAG Systems**, and **AI Agents**, synthesized directly from the architectural design and implementation of the **Cognix** platform. Includes senior/staff-level interview questions with battle-tested answers.

---

## Table of Contents
1. [Executive Architecture Overview](#1-executive-architecture-overview)
2. [Software Engineering (SDE) & Clean Code Patterns](#2-software-engineering-sde--clean-code-patterns)
3. [System Design & Distributed Architectures](#3-system-design--distributed-architectures)
4. [Authentication, Authorization & Security Architecture](#4-authentication-authorization--security-architecture)
5. [Document Processing & Recursive Chunking Engine](#5-document-processing--recursive-chunking-engine)
6. [Vector Databases & High-Dimensional Search (Qdrant / HNSW)](#6-vector-databases--high-dimensional-search-qdrant--hnsw)
7. [Advanced RAG & Query Intelligence Architecture](#7-advanced-rag--query-intelligence-architecture)
8. [Agentic Systems & The ReAct Autonomous Loop](#8-agentic-systems--the-react-autonomous-loop)
9. [Database Engineering (PostgreSQL, SQLAlchemy 2.0 Async, Migrations)](#9-database-engineering-postgresql-sqlalchemy-20-async-migrations)
10. [Resilience, Fault Tolerance & Operations](#10-resilience-fault-tolerance--operations)
11. [Comprehensive Senior/Staff Engineer Interview Questions & Detailed Answers](#11-comprehensive-seniorstaff-engineer-interview-questions--detailed-answers)
    - [Category A: SDE, Python AsyncIO & Design Patterns](#category-a-sde-python-asyncio--design-patterns)
    - [Category B: System Design, Scalability & Distributed Systems](#category-b-system-design-scalability--distributed-systems)
    - [Category C: Vector Databases, RAG & Search Mathematics](#category-c-vector-databases-rag--search-mathematics)
    - [Category D: AI Agents, Guardrails & Token Economics](#category-d-ai-agents-guardrails--token-economics)
    - [Category E: Security, Cryptography & Multi-Tenancy](#category-e-security-cryptography--multi-tenancy)

---

## 1. Executive Architecture Overview

Cognix is an **Enterprise Multi-Tenant AI Knowledge Platform** architected to turn raw, heterogeneous documents (PDFs, DOCX, Markdown, Text) into semantically searchable knowledge bases capable of powering contextual Q&A and agentic workflows.

```
                              ┌───────────────────────────────────┐
                              │     Client (Next.js / SDK)        │
                              └─────────────────┬─────────────────┘
                                                │ HTTPS / SSE
                                                ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ FastAPI Application Gateway                                                            │
│ ┌────────────────────────────────────────────────────────────────────────────────────┐ │
│ │ Middleware Stack: RateLimitMiddleware (Sliding/Fixed Window) → CORS → Context      │ │
│ └────────────────────────────────────────────────────────────────────────────────────┘ │
│ ┌────────────────────────────────────────────────────────────────────────────────────┐ │
│ │ Security & Auth: Argon2id Hashing, JWTs, Token Reuse Detector, RBAC Enforcement   │ │
│ └────────────────────────────────────────────────────────────────────────────────────┘ │
│ ┌───────────────────────┬───────────────────────────────┬────────────────────────────┐ │
│ │ Document Management   │ Query Intelligence & RAG      │ ReAct Agent Loop           │ │
│ │ Storage Strategy      │ Router, Classifier, HyDE,     │ Tool Registry, SSE Stream, │ │
│ │ (Local / S3)          │ Compressor, Prompt Builder    │ Guardrails (Cost/Steps)    │ │
│ └───────────┬───────────┴───────────────┬───────────────┴─────────────┬──────────────┘ │
│             │                           │                             │                │
│             ▼                           ▼                             ▼                │
│ ┌─────────────────────────┐ ┌─────────────────────────────┐ ┌────────────────────────┐ │
│ │ In-Process Async Worker │ │ Qdrant Vector DB Client     │ │ OpenAI API Client      │ │
│ │ 5-Stage Pipeline Engine │ │ (HNSW, Cosine Metric,       │ │ (GPT-4o, Embeddings    │ │
│ │ Checkpointing & Retries │ │  Strict Tenant Filtering)   │ │  Token Budgeting)      │ │
│ └───────────┬─────────────┘ └──────────────┬──────────────┘ └─────────────┬──────────┘ │
└─────────────┼──────────────────────────────┼──────────────────────────────┼────────────┘
              ▼                              ▼                              ▼
    ┌──────────────────┐           ┌──────────────────┐           ┌──────────────────┐
    │  PostgreSQL 16   │           │   Qdrant Engine  │           │   OpenAI / LLMs  │
    │  (Relational DB) │           │   (Vector Store) │           │   (Inference)    │
    └──────────────────┘           └──────────────────┘           └──────────────────┘
```

---

## 2. Software Engineering (SDE) & Clean Code Patterns

### 2.1 Factory Pattern & Strategy Pattern
- **Storage Strategy (`StorageBackend`)**: An abstract base class (`ABC`) defines the uniform contract: `save()`, `get()`, `delete()`, `exists()`, `get_download_url()`.
  - Concrete strategies: `LocalStorage` (for local development/testing) and `S3Storage` (for production AWS/MinIO object store).
  - Swappable at runtime via the environment configuration without altering service code.
- **Extractor Factory (`ExtractorFactory`)**: Dynamically resolves the appropriate extractor (`PDFExtractor`, `DocxExtractor`, `TextExtractor`, `MarkdownExtractor`) based on MIME type or file extension.

### 2.2 Modern FastAPI Lifespan Manager
- Replaced deprecated `@app.on_event("startup")` and `shutdown` events with `@asynccontextmanager async def lifespan(app: FastAPI)`.
- Guarantees resource allocation and clean teardown: initializes Qdrant collections, spins up the background `job_queue` workers, and cleanly cancels worker tasks and closes database pools upon shutdown.

### 2.3 Layered Domain Architecture
- **Routers (`app/api/v1/`)**: Pure HTTP layer handling payload validation (Pydantic), deserialization, and HTTP response codes.
- **Services (`app/services/`)**: Encapsulates business logic, database transactions, and coordinates multi-step domain operations.
- **Core (`app/core/`)**: Low-level infrastructure wrappers (database engine, vector client, LLM integrations, pipeline executor, security primitives).
- **Models & Schemas (`app/models/`, `app/schemas/`)**: Strict separation between SQLAlchemy ORM database models and Pydantic DTOs (Data Transfer Objects).

### 2.4 Unified Exception Hierarchy
- Single root custom exception `CognixError(message, code, status_code, details)`.
- Subclasses: `AuthenticationError` (401), `AuthorizationError` (403), `NotFoundError` (404), `ValidationError` (422), `RateLimitError` (429), `ExternalServiceError` (502).
- Handled centrally at the FastAPI application level via `@app.exception_handler(CognixError)`, ensuring **deterministic, standardized JSON error payloads** across all endpoints.

---

## 3. System Design & Distributed Architectures

### 3.1 Multi-Tenancy Architecture
- **Data Isolation**: Every relational table contains a `tenant_id` foreign key referencing the `tenants` table.
- **Index Optimization**: `tenant_id` is indexed across all tables (`documents`, `users`, `jobs`, `collections`) to ensure sub-millisecond query isolation.
- **Vector Isolation**: In Qdrant, points are tagged with `tenant_id` in their payload. Every semantic search query enforces a **mandatory `must` match filter** on `tenant_id`. No query can execute across tenant boundaries.

### 3.2 Asynchronous Document Processing Pipeline
Heavy operations (file extraction, chunking, OpenAI vector embeddings, Qdrant index insertion) run asynchronously off the main HTTP request thread.
- **In-Process Job Queue (`JobQueue`)**: Uses `asyncio.Queue` bounded by an `asyncio.Semaphore(settings.pipeline_max_concurrent_jobs)` to prevent thread/coroutine exhaustion and OOM.
- **State Machine**:
  ```
  [queued] ──► [processing] ──► [completed]
                    │
                    ▼ (on transient error)
               [retrying] ──► (back to processing)
                    │
                    ▼ (retries exhausted or permanent error)
                [failed]
  ```
- **Checkpointing**: Every stage (`validate` -> `extract` -> `chunk` -> `embed` -> `index`) records stage progress, weight, and intermediate data in PostgreSQL. If the process is interrupted, progress is observable and recoverable.

### 3.3 Scalability Path: In-Process Queue vs. Celery / Kafka
- **Current (In-Process)**: Zero external dependency, zero serialization overhead, single node.
- **Scale-Out Trigger**: When horizontally scaling across multiple containers/nodes, swap the `JobQueue` implementation with Celery + Redis or RabbitMQ/Kafka. The domain service `PipelineService` abstracts the queue so zero business logic changes.

---

## 4. Authentication, Authorization & Security Architecture

### 4.1 Cryptographic Primitives: Argon2id vs. Bcrypt vs. SHA-256
- **Password Hashing**: Uses **Argon2id** (winner of the Password Hashing Competition). Unlike standard bcrypt, Argon2id provides memory-hardness resistant to GPU/ASIC brute-force cracking.
- **Refresh Token Storage**: Stored as **SHA-256 hashes**. Because refresh tokens possess high cryptographic entropy (UUIDs / cryptographically random bytes), slow hashing (bcrypt/argon2) is unnecessary and would add database latency on every token refresh.
- **Timing Attack Mitigation**: Password and hash verifications use constant-time comparisons (`verify_password`), ensuring attackers cannot infer password characters via timing differentials.

### 4.2 Refresh Token Rotation with Automatic Breach Detection
- **Mechanism**: Every time `/auth/refresh` is hit, the existing refresh token is immediately revoked (`is_revoked = True`), its replacement pointer (`replaced_by_id`) is saved, and a newly minted refresh token is returned.
- **Token Reuse Attack Detection**:
  - If an attacker intercepts an old refresh token and tries to use it, the system detects that the token was already revoked.
  - **Immediate Defense**: The system immediately revokes **all active tokens** for that user account (`_revoke_all_tokens_for_user`), terminates all sessions, and logs a critical security alert.

### 4.3 Role-Based Access Control (RBAC)
- Hierarchy: `VIEWER (0) < EDITOR (1) < ADMIN (2)`.
- Evaluated declaratively via FastAPI dependencies (`get_current_active_user`, `require_role(UserRole.EDITOR)`).

---

## 5. Document Processing & Recursive Chunking Engine

### 5.1 The Text Extraction Layer
- **PDF**: Handled by `PyMuPDF` (`fitz`), extracting text page-by-page while tracking layout and page boundaries.
- **DOCX**: Handled by `python-docx`, parsing paragraphs, tables, and section headings (`Heading 1`, `Heading 2`).
- **Markdown / Plaintext / HTML**: Handled with `markdown`, `beautifulsoup4`, stripping markup while preserving semantic structural markers.

### 5.2 Recursive Structure-Aware Chunking Engine
Naive fixed-character chunking destroys syntactic context (splitting numbers, words, or sentences in half). Cognix implements **Recursive Structure-Aware Chunking**:
1. **Initial Structural Segmentation**: Split along natural structural markers: headings, sections, or page boundaries.
2. **Recursive Token-Budget Fallback**:
   - Level 1: Double newlines (`\n\n` paragraphs).
   - Level 2: Single newlines (`\n`).
   - Level 3: Sentence boundaries (`(?<=[.?!])\s+`).
   - Level 4: Token-level splitting via `tiktoken` (`cl100k_base` / `gpt-4o`).
3. **Small Chunk Consolidation**: Segments with `< 25%` of `chunk_size` are merged with adjacent segments to avoid creating low-entropy, wasteful vector embeddings.
4. **Token-Aware Overlap**: Adjacent chunks carry an overlap of $N$ tokens (default: 50 tokens) prepended to the subsequent chunk. This preserves relational continuity across boundaries.
5. **Deduplication Checksum**: Each chunk computes a SHA-256 checksum over its normalized content for content integrity and deduplication.

---

## 6. Vector Databases & High-Dimensional Search (Qdrant / HNSW)

### 6.1 Vector Indexing with HNSW
Cognix uses **Qdrant** with Hierarchical Navigable Small World (HNSW) graphs:
- **Vector Dimensions**: 1536 (OpenAI `text-embedding-3-small`).
- **Distance Metric**: **Cosine Similarity** ($\cos(\theta) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\| \|\mathbf{v}\|}$).
- **Graph Topology**:
  - $M = 16$: Number of bidirectional links per node in the graph. Higher $M$ increases recall at the expense of memory.
  - $ef\_construct = 100$: Search depth when building the index. Higher values improve the index quality.
- **Payload Indexing**: Dedicated keyword schema indexes on `tenant_id` and `document_id`. This enables sub-millisecond filtering before or during graph exploration (pre-filtering vs single-stage filtering in Qdrant).

### 6.2 Pre-filtering vs. Post-filtering
- **Post-filtering Flaw**: Standard ANN searches top $K$ points in the entire database, then removes non-matching tenants. If a tenant has few documents, post-filtering yields 0 results.
- **Qdrant Single-Stage Filtered HNSW**: Qdrant applies payload filters directly while traversing the HNSW graph, guaranteeing $K$ matching results within the tenant.

---

## 7. Advanced RAG & Query Intelligence Architecture

Cognix moves beyond naive "Retrieve-and-Generate" into a multi-tiered **Query Intelligence System**:

```
User Query ──► [Query Classifier] 
                     │
     ┌───────────────┼────────────────────────┐
     ▼               ▼                        ▼
Conversational      Meta                  Informational
(Bypasses Search)  (SQL Query)                │
                                              ▼
                                     [Query Rewriter] (Chat History Context)
                                              │
                      ┌───────────────────────┴───────────────────────┐
                      ▼                                               ▼
               [HyDE Generator]                              [Multi-Query Generator]
          (Hypothetical Doc Embedding)                      (Alternative Query Angles)
                      │                                               │
                      └───────────────────────┬───────────────────────┘
                                              ▼
                                   [Vector Retrieval (Qdrant)]
                                              │
                                              ▼
                                 [Contextual Compressor]
                                              │
                                              ▼
                                  [Prompt Budgeting & LLM]
```

### 7.1 Hybrid Query Classification
- **Rule-Based Fast Path**: RegEx patterns check for greetings (`Conversational`), document metadata queries (`Meta`), or explicit comparisons. Cost: 0ms, \$0.
- **LLM Nuanced Fallback**: Classifies complex queries into `FACTUAL`, `ANALYTICAL`, `COMPARISON`, or `SUMMARIZATION`.
- Dynamically sets `temperature`, number of chunks ($K$), and retrieval strategy.

### 7.2 Query Rewriting & Resolving Coreferences
In multi-turn chat, a user might ask: *"What was their revenue in 2024?"* followed by *"Did it increase compared to the previous year?"*.
- The `QueryRewriter` uses chat history to rewrite ambiguous questions into standalone search statements: *"Did Acme Corp's revenue increase in 2024 compared to 2023?"*.

### 7.3 HyDE (Hypothetical Document Embeddings)
- **Problem**: Queries are questions; documents are answers. Dense embeddings of short questions often don't match the linguistic phrasing of long document passages.
- **Solution**: The LLM creates a hypothetical excerpt answering the question. The hypothetical text is embedded and searched against Qdrant, dramatically improving recall for conceptual queries.

### 7.4 Contextual Compression
- Rather than passing whole 500-token chunks into the LLM context, the compressor scores chunk sentences or extracts only the relevant sentences answering the query, eliminating prompt bloat.

### 7.5 Token Budget Allocation
Fixed limits prevent context window overflow and contain costs:
- System Prompt: 500 tokens
- Chat History: 2,000 tokens (sliding window, oldest trimmed first)
- Retrieved Context: 4,000 tokens (strict cutoff)
- LLM Output Reserve: 1,500 tokens

---

## 8. Agentic Systems & The ReAct Autonomous Loop

Cognix implements a custom **ReAct (Reasoning + Acting)** autonomous agent loop:

```
                          ┌───────────────────────────┐
                          │   User Prompt + Context   │
                          └─────────────┬─────────────┘
                                        │
                                        ▼
                                ┌───────────────┐
                    ┌──────────►│ LLM Reasoning │
                    │           └───────┬───────┘
                    │                   │
                    │         Has tool_calls?
                    │         /               \
                 YES         /                 \ NO (Final Answer)
                    │       ▼                   ▼
            ┌───────────────┴────────┐       ┌────────────────────────┐
            │ Check Guardrails       │       │ Stream Answer via SSE  │
            │ (Steps, Budget, Cost)  │       └────────────────────────┘
            └───────────────┬────────┘
                            │
                            ▼
            ┌────────────────────────┐
            │ Execute Tool via       │
            │ ToolRegistry           │
            └───────────────┬────────┘
                            │
                            └────────────────┘
```

### 8.1 Tool Registry & OpenAI Function Calling
- Tools (`search_documents`, `calculate`, `compare_data`) are registered as typed Python coroutines.
- Automatically converted into JSON Schema format accepted by `gpt-4o` function calling.

### 8.2 Guardrails & Defenses
Without guardrails, agents can run into infinite loops or make uncontrolled tool calls:
- **Max Steps Cap**: Defaults to 10 iterations.
- **Token Budget Cap**: Halts if cumulative tokens exceed 50,000.
- **Financial Cost Budget**: Tracks input/output token pricing; halts if cost exceeds \$0.50 for a single user turn.
- **Timeout Circuit Breaker**: Hard execution ceiling (60 seconds total; 15 seconds per individual tool).
- **Destructive Tool Gate**: Blocks destructive calls (`delete`, `modify`) unless explicitly permitted.

---

## 9. Database Engineering (PostgreSQL, SQLAlchemy 2.0 Async, Migrations)

### 9.1 Connection Pool Architecture
- Powered by `asyncpg` and SQLAlchemy 2.0's `create_async_engine`.
- Configured with `pool_size=20`, `max_overflow=10`, `pool_timeout=30`, `pool_recycle=3600`, and `pool_pre_ping=True` (handles DB restarts cleanly).
- Sessions are yielded via async context managers (`get_session`), ensuring connections are always returned to the pool even during unhandled exceptions.

### 9.2 Preventing the SQLAlchemy Greenlet Spawn Bug
- Configured with `expire_on_commit=False`.
- *Why*: By default, SQLAlchemy expires ORM attributes after `commit()`. In an async event loop, accessing an expired attribute later triggers a lazy-load on a closed greenlet thread, crashing with `MissingGreenlet`. `expire_on_commit=False` eliminates this completely.

### 9.3 Primary Key Strategy: UUIDv7 vs. UUIDv4
- Cognix uses **UUIDv7**:
  - Contains a 48-bit millisecond timestamp prefix followed by cryptographically random bits.
  - **B-Tree Friendly**: Because it is time-ordered, new records insert sequentially at the end of the B-tree index, avoiding random disk page splits and fragmentation caused by UUIDv4.

---

## 10. Resilience, Fault Tolerance & Operations

### 10.1 Exponential Backoff with Jitter
- Used on all outbound API calls (OpenAI, Qdrant).
- Formula: $\text{Delay} = \min(\text{max\_delay}, \text{base\_delay} \times 2^{\text{attempt}}) \times \text{Uniform}(0.5, 1.5)$
- **Jitter** prevents the **thundering herd problem**, where hundreds of simultaneous failing workers retry at the exact same sub-second interval.

### 10.2 Transient vs. Permanent Errors
- `PermanentError` (e.g., file corrupted, missing required metadata, invalid credentials) fails immediately without retry.
- `RetryableError` (e.g., HTTP 429 Rate Limit, HTTP 503 Service Unavailable, network timeouts) backs off and retries up to $N$ times.

### 10.3 In-Memory Rate Limiting
- `RateLimitMiddleware` maintains sliding/fixed window counters per IP and per user token.
- Returns standard HTTP `429 Too Many Requests` with a `Retry-After: 60` response header.

---

## 11. Comprehensive Senior/Staff Engineer Interview Questions & Detailed Answers

---

### Category A: SDE, Python AsyncIO & Design Patterns

#### Q1: Why did Cognix adopt an async framework (FastAPI/asyncpg) over synchronous alternatives like Flask/Django with Gunicorn workers?
**Answer:**
In an enterprise RAG and Agentic platform, the majority of the thread's life cycle is spent waiting on **I/O bound operations**:
1. Waiting for PostgreSQL database queries.
2. Waiting for disk/S3 file streaming during document upload.
3. Waiting for remote OpenAI API calls (vector embeddings and token generation, which take hundreds of milliseconds to seconds).
4. Waiting for Qdrant vector database similarity searches.

In a synchronous architecture, each thread is blocked during these waits. Serving 100 concurrent RAG queries would require 100 OS-level threads, each consuming 8–10MB of memory and inducing heavy kernel context-switching overhead.

With Python's `asyncio` event loop and `uvicorn`, a single process handles thousands of concurrent requests cooperatively. When an endpoint awaits an OpenAI response or database query, the event loop yields execution to handle other incoming requests. This achieves dramatically higher throughput and orders of magnitude lower memory utilization.

---

#### Q2: What causes the `sqlalchemy.exc.MissingGreenlet` error in async SQLAlchemy, and how is it prevented in Cognix?
**Answer:**
SQLAlchemy's ORM was historically built around synchronous lazy loading: accessing an un-loaded relationship (e.g., `user.tenant`) triggers a synchronous database query behind the scenes. In async mode (`AsyncSession`), synchronous I/O cannot be executed inside the async event loop without an explicit greenlet context.

There are two primary triggers and solutions:
1. **Attribute Expiration on Commit**: By default, `session.commit()` expires all loaded instance attributes. Accessing `document.title` afterward tries to refresh the attribute synchronously, throwing `MissingGreenlet`. We fix this globally in `async_sessionmaker(engine, expire_on_commit=False)`.
2. **Relationship Lazy Loading**: Accessing relationships without eager loading triggers lazy loads. In Cognix, we configure explicit eager loading using `lazy="selectin"` on relationships (such as `Document.uploader` and `User.tenant`) or write queries using `select(User).options(selectinload(User.tenant))`.

---

#### Q3: Explain how the Strategy Pattern was implemented for file storage and why it matters for enterprise testability.
**Answer:**
In `app/core/storage/base.py`, we define an abstract base class `StorageBackend` specifying methods: `save()`, `get()`, `delete()`, `exists()`, and `get_download_url()`.
Concrete classes `LocalStorage` and `S3Storage` inherit from this interface. A factory function `get_storage_backend()` reads application settings and instantiates the proper class.

**Benefits:**
- **Zero Business Logic Coupling**: `DocumentService` interacts only with the abstract interface. It doesn't know or care whether files reside on a POSIX filesystem or an AWS S3 bucket.
- **Hermetic Unit Testing**: In CI/CD pipelines, we can swap in a mock or in-memory storage implementation without spinning up LocalStack or AWS credentials, making tests deterministic and fast.
- **Enterprise Portability**: Customers who cannot use public cloud storage (e.g., air-gapped on-premise deployments) can configure MinIO or local shared NVMe volumes purely via environment flags.

---

### Category B: System Design, Scalability & Distributed Systems

#### Q4: Walk through the end-to-end lifecycle of an uploaded document in Cognix. How is eventual consistency managed?
**Answer:**
1. **Upload Initiation**:
   - The user POSTs a file to `/api/v1/documents/upload`.
   - The file is validated (MIME type check, magic byte sniffing, size limits).
   - The SHA-256 checksum is calculated. If duplicate exists, the existing document metadata is returned.
   - The file is written to storage via `StorageBackend.save()` with the key pattern: `tenants/{tenant_id}/documents/{doc_id}/v{version}/{filename}`.
   - A `Document` row is created in PostgreSQL with status `UPLOADED`.
   - A background `Job` row is created with status `QUEUED`.
   - The API immediately returns HTTP 202 (Accepted) with the `document_id` and `job_id`.
2. **Background Execution**:
   - The in-process `JobQueue` worker picks up the `job_id`.
   - **Stage 1 (Validate)**: Verifies file existence and integrity.
   - **Stage 2 (Extract)**: Uses `ExtractorFactory` to convert PDF/Word/Markdown into normalized text and page maps.
   - **Stage 3 (Chunk)**: The `ChunkingEngine` performs recursive token-aware chunking with structural boundary detection and overlap.
   - **Stage 4 (Embed)**: Batches of 100 chunks are sent to OpenAI's embedding API with retry policies.
   - **Stage 5 (Index)**: Vectors and metadata payloads are upserted into Qdrant in batches.
3. **Completion**:
   - The document status is updated to `READY`.
   - The job is marked `COMPLETED` with timing metrics.
   - The UI polls or receives a WebSocket/SSE event to notify the user.

---

#### Q5: If the Cognix backend scales from 1 server to 50 nodes behind a round-robin load balancer, what architectural components break and how must they be redesigned?
**Answer:**
1. **In-Process Job Queue (`asyncio.Queue`)**:
   - *Problem*: Queue state resides in a single node's RAM. If an upload hits Node A, Node B cannot see or process the job. If Node A restarts, pending in-memory jobs are lost.
   - *Fix*: Replace `JobQueue` with a distributed task broker like **Celery / Temporal / ARQ** backed by **Redis** or **RabbitMQ**.
2. **In-Memory Rate Limiting (`RateLimitMiddleware`)**:
   - *Problem*: Rate limit counts are stored in local dictionaries (`self._counters`). A malicious client can send 60 requests/min to each of the 50 nodes (3,000 requests/min total) without being blocked.
   - *Fix*: Migrate rate limiting to **Redis** using a Lua script implementing a sliding-window log or token-bucket algorithm.
3. **Local File Storage (`LocalStorage`)**:
   - *Problem*: If Node A saves a file to its local `/uploads` directory, Node B will throw `FileNotFoundError` when attempting to process or read it.
   - *Fix*: Enforce **S3 / GCS / Azure Blob Storage** or mount a shared NFS/EFS cluster volume across all nodes.
4. **WebSocket/SSE Connections for Streaming**:
   - *Problem*: Agent response streams and status updates need to reach the client regardless of which node executes the background job.
   - *Fix*: Use a **Redis Pub/Sub** or **Kafka** message bus to broadcast pipeline and job events across all backend nodes.

---

### Category C: Vector Databases, RAG & Search Mathematics

#### Q6: How does Cosine Distance differ from Dot Product and Euclidean Distance in high-dimensional vector search? Why is Cosine Distance ideal for text embeddings?
**Answer:**
Let $\mathbf{u}$ and $\mathbf{v}$ be two vectors:
- **Euclidean ($L_2$) Distance**: $d(\mathbf{u}, \mathbf{v}) = \sqrt{\sum (u_i - v_i)^2}$. Measures the geometric distance between point coordinates. Highly sensitive to vector magnitude (text length).
- **Dot Product**: $\mathbf{u} \cdot \mathbf{v} = \sum u_i v_i$. Measures both directional alignment and magnitude.
- **Cosine Similarity**:
  $$\cos(\theta) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\| \|\mathbf{v}\|}$$
  Measures purely the angular orientation between two vectors in high-dimensional space, disregarding magnitude.

**Why Cosine Distance is preferred for RAG**:
In natural language processing, two passages may discuss the exact same semantic topic, but one passage may be concise (50 words) while the other is verbose (300 words). If embeddings are not normalized, Euclidean distance penalizes the length difference. Cosine similarity evaluates whether the semantic directions match, regardless of length.
*(Note: If embedding vectors are normalized to unit length $\|\mathbf{u}\| = 1$, Dot Product and Cosine Similarity are mathematically identical, and Dot Product is computationally faster).*

---

#### Q7: Explain HNSW (Hierarchical Navigable Small World). What are the trade-offs of the parameters $M$ and $ef\_construct$?
**Answer:**
HNSW is a multi-layer graph-based algorithm for Approximate Nearest Neighbor (ANN) search:
- **Architecture**: Inspired by skip-lists. The bottom layer (Layer 0) contains all vectors connected in a dense proximity graph. Higher layers contain exponentially fewer vectors with longer-range links.
- **Search Process**: Search starts at the top layer with greedy routing (finding the closest entry point), hops down through layers until it reaches Layer 0, where it refines the search locally. This gives logarithmic $O(\log N)$ search complexity.
- **Parameters**:
  - **$M$ (Max edges per node)**: Determines the maximum number of bidirectional connections each node maintains. Higher $M$ improves recall and search accuracy for clustered or high-dimensional data, but increases index construction time and RAM usage. (Cognix uses $M=16$).
  - **$ef\_construct$ (Exploration factor during index build)**: Controls the size of the dynamic priority queue evaluated during index construction. A larger $ef\_construct$ evaluates more candidates when wiring edges, creating a higher-quality graph with better recall, but slows down indexing time. (Cognix uses $ef\_construct=100$).
  - **$ef$ (Search runtime parameter)**: Controls the search accuracy vs. latency at query time.

---

#### Q8: What is HyDE (Hypothetical Document Embeddings), and why does it outperform standard similarity search on abstract queries?
**Answer:**
- **The Asymmetry Problem**: In traditional RAG, we embed a short, interrogative user query (e.g., *"How do interest rates affect tech stock valuations?"*) and compare it to declarative document chunks (e.g., *"Discounted cash flow models heavily penalize future earnings when benchmark yields climb..."*). Because the syntactic structure and vocabulary of questions differ from statements, their vectors may not align closely in embedding space.
- **HyDE Mechanism**:
  1. We prompt a zero-shot LLM (e.g., `gpt-4o-mini`) with: *"Write a passage answering the question: [Query]"*.
  2. The LLM generates a synthetic, hypothetical document passage. Even if factually hallucinated, it contains the correct **domain terminology, syntax, and conceptual patterns** of an answer.
  3. We embed this synthetic passage instead of the raw question.
  4. We search Qdrant using the hypothetical passage vector.
- **Result**: Dense vector search retrieves actual documents that linguistically and semantically match the hypothetical answer, significantly improving recall on vague or abstract queries.

---

### Category D: AI Agents, Guardrails & Token Economics

#### Q9: Detail the inner workings of the ReAct (Reason + Act) loop in Cognix. What stops an agent from getting trapped in an infinite execution loop?
**Answer:**
The ReAct loop operates as follows:
1. **Prompt Assembly**: The agent is provided a system prompt detailing available tools (via OpenAI tool/function schemas), user query, and historical chat turns.
2. **Model Call**: The LLM is invoked with `tool_choice="auto"`.
3. **Branching**:
   - If the model responds with regular text: That text is the final answer. The loop terminates, and the response is streamed to the client.
   - If the model returns `tool_calls`: The assistant message containing the tool calls is appended to the message history.
4. **Execution**: The `ToolRegistry` parses tool arguments, validates them, and invokes the asynchronous tool implementation.
5. **Observation Return**: The tool output string is packaged into a message with `role="tool"` and matching `tool_call_id`, then appended to the message array.
6. **Recurse**: The loop calls the LLM again with the updated history.

**Infinite Loop Defenses (Guardrails)**:
Without safeguards, an agent can get stuck (e.g., repeatedly searching with different keywords if a tool returns empty results). Cognix enforces four strict circuit breakers in `AgentGuardrails`:
1. **Max Steps**: Halts execution if iterations exceed 10.
2. **Total Token Budget**: Terminates if cumulative session tokens exceed 50,000.
3. **Financial Cost Cap**: Calculates real-time cost based on input/output token counters ($0.50 cap per query).
4. **Wall-Clock Timeout**: A global 60-second limit via `asyncio.wait_for`.

---

#### Q10: How do you stream an AI Agent's thought process, tool execution events, and final markdown tokens to a frontend without breaking HTTP connections?
**Answer:**
Cognix uses **Server-Sent Events (SSE)** over standard HTTP (`text/event-stream`).
- **Protocol**: SSE maintains a persistent, unidirectional HTTP connection from server to client.
- **Event Framing**: The server sends typed JSON payloads structured as:
  ```
  data: {"type": "step_start", "step": 1}

  data: {"type": "tool_call", "tool": "search_documents", "args": {"query": "Q4 earnings"}}

  data: {"type": "tool_result", "tool": "search_documents", "result": "Revenue: $50M"}

  data: {"type": "token", "content": "According to the Q4 report..."}

  data: {"type": "done", "duration_ms": 1420}
  ```
- **Advantages over WebSockets**: SSE runs over standard HTTP/1.1 or HTTP/2, requires no special proxy configurations, traverses corporate firewalls effortlessly, supports native browser reconnections (`EventSource`), and is lightweight for read-only streaming.

---

### Category E: Security, Cryptography & Multi-Tenancy

#### Q11: Explain how Refresh Token Rotation works in Cognix and how it neutralizes stolen refresh token attacks.
**Answer:**
In standard JWT setups, if a long-lived refresh token is stolen from client storage (XSS attack), the attacker can generate access tokens until the refresh token expires.

Cognix implements **Single-Use Refresh Token Rotation with Immediate Family Invalidation**:
1. Every refresh token is stored in PostgreSQL as a SHA-256 hash with fields: `is_revoked`, `expires_at`, and `replaced_by_id`.
2. When the legitimate client sends Refresh Token $R_1$ to `/auth/refresh`:
   - The server verifies $R_1$, issues access token $A_2$ and new refresh token $R_2$.
   - $R_1$ is marked `is_revoked = True` and its `replaced_by_id` is set to $R_2$'s ID.
3. **Attack Scenario (Token Reuse)**:
   - Suppose an adversary intercepted $R_1$ earlier and tries to call `/auth/refresh` with $R_1$.
   - The server looks up $R_1$ and notices `is_revoked == True`.
   - **Breach Protocol Triggered**: The server detects token reuse. Because it cannot distinguish whether the legitimate user or the attacker is calling, it assumes a credential leak.
   - It executes `_revoke_all_tokens_for_user()`, immediately invalidating $R_2$, $R_1$, and all other existing sessions for that user.
   - The adversary is denied access, and the legitimate user is forced to log in again with their password, completely neutralizing the stolen token family.

---

#### Q12: Why are UUIDv7 identifiers superior to UUIDv4 and auto-incrementing BigInts in distributed multi-tenant databases?
**Answer:**
1. **Compared to Auto-Incrementing BigInts**:
   - *Security Risk*: Sequential IDs (e.g., `/api/documents/1042`) allow attackers to enumerate resources (Insecure Direct Object Reference / IDOR) and determine total business volume.
   - *Distributed Contention*: Auto-increment requires a single central coordinator or database sequence lock, which becomes a bottleneck in distributed sharded databases.
2. **Compared to UUIDv4**:
   - *Index Fragmentation*: UUIDv4 values are completely random (122 pseudo-random bits). When inserted into a PostgreSQL B-Tree index, they land at random memory/disk pages. As tables exceed RAM size, this causes constant disk page reading, writing, and page splitting, severely degrading write throughput.
3. **The UUIDv7 Advantage**:
   - UUIDv7 combines a **48-bit Unix millisecond timestamp** with **74 bits of randomness**.
   - **Monotonically Increasing**: Because new IDs have larger timestamp prefixes, they append sequentially to the right side of the B-tree index, ensuring minimal page splits and high write performance identical to integer sequences, while preserving global uniqueness and unguessability.

---

## 12. Architectural Summary & Production Checklist

| Dimension | Implementation in Cognix | Production Benefit |
| :--- | :--- | :--- |
| **Framework** | FastAPI + Uvicorn + AsyncIO | Non-blocking high-concurrency I/O |
| **Database** | PostgreSQL 16 + SQLAlchemy 2.0 Async | Robust ACID transactions, JSONB, connection pooling |
| **Primary Keys** | UUIDv7 | High-performance B-tree clustering without enumeration risk |
| **Security** | Argon2id + JWT + Token Rotation | Defense against GPU brute force and stolen token reuse |
| **Multi-Tenancy** | Hard Tenant Filtering in SQL & Qdrant | Guaranteed data isolation across tenants |
| **Processing** | Bounded Async Worker + Checkpointing | Prevents OOM crashes; enables resilient stage retries |
| **Vector Engine** | Qdrant HNSW + Payload Indexing | Fast approximate nearest neighbors with metadata filtering |
| **RAG Pipeline** | Query Routing + HyDE + Compression | High precision/recall with minimized token costs |
| **Agent Design** | ReAct Loop + Circuit-Breaker Guardrails | Autonomous tool execution without runaway costs or infinite loops |

