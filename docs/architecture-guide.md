# Project Architecture Guide (Roman Urdu)

Is file ka maqsad project ko shuru se samjhana hai: user kya karta hai, har service kya karti hai, paper kahan save hota hai, aur Docker ke zariye app kaise chalta hai.

## 1. Project ek nazar mein

Project ka naam **AI Research Assistant Agent with Retrieval Augmented Analysis for Automated Literature Review** hai. Is web app mein user research papers upload ya search karke library mein add karta hai. Phir agent un papers ke relevant passages dhoondta hai aur Gemini se source aur page citations ke saath jawab banwata hai.

```mermaid
flowchart LR
    U[Researcher ka browser] -->|UI, port 5173| FE[React frontend]
    FE -->|HTTP / streaming, port 8000| API[FastAPI backend]
    API --> AG[LangGraph research agent]
    AG -->|search / answer generation| GEM[Gemini API]
    AG -->|paper search| EXT[arXiv / Semantic Scholar]
    API -->|PDFs aur chunks| CH[ChromaDB]
    API -->|runs, parameters, metrics| MF[MLflow server, port 5000]
    CH --- DV[(app_data volume)]
    MF --- MV[(mlflow_data volume)]
```

**Seedhi baat:** frontend screen dikhata hai; API kaam sambhalti hai; agent decide karta hai kaunse research tools use hon; ChromaDB paper passages dhoondta hai; Gemini jawab likhta hai; MLflow run ki details record karta hai.

## 2. User sawal se jawab tak

1. User browser mein task likhta hai, jaise “What are the two sublayers in each Transformer encoder layer?”
2. React frontend task FastAPI ko bhejta hai. Frontend progress events bhi receive karta hai, is liye user ko agent ke steps nazar aate hain.
3. FastAPI task ko LangGraph workflow mein deta hai. Workflow mode pehchanta hai: answer, summarize, search, compare ya literature review.
4. Agent apne available tools se kaam karta hai. Misal ke taur par library dekhna, online paper search karna, open-access PDF add karna, ya ChromaDB se passages retrieve karna.
5. RAG retrieval user ke sawal ko embedding mein badalta hai, ChromaDB se milte-julte passages nikalta hai, aur zyada se zyada paanch relevant passages deta hai.
6. Gemini ko user ka sawal aur retrieved passages milte hain. Usay un passages tak mehdood reh kar jawab aur paper/page citations likhne ko kaha jata hai.
7. Backend citations ko retrieved paper aur page ke saath check karta hai. Agar source kamzor ho ya citation match na kare to UI mein “Please check the evidence” caution dikh sakti hai.
8. Agent result frontend ko bhejta hai. MLflow isi task ka mode, model, evidence/paper counts, tool calls, status aur citation checks record karta hai.

**RAG ka matlab:** jawab dene se pehle apni indexed library se relevant matn dhoondhna. Is project mein jawab ka research evidence ChromaDB ke chunks se aata hai. Gemini passages ko samajh kar jawab likhta hai; ChromaDB khud prose jawab nahi likhta.

## 3. Naya paper library mein kaise jata hai

```mermaid
flowchart TD
    A[PDF upload ya Add to library] --> B[FastAPI PDF validation]
    B --> C[PDF uploads folder mein save]
    C --> D[PyMuPDF har page ka text nikalta hai]
    D --> E[Text saaf hota aur chunks bante hain]
    E --> F[all-MiniLM-L6-v2 embeddings]
    F --> G[Chroma collection research_papers]
    G --> H[paper title, ID aur page metadata ke saath save]
```

- Upload endpoint file type, PDF signature aur size check karta hai.
- PyMuPDF text ko page-by-page read karta hai. Page number metadata ke taur par rakha jata hai.
- Text 1,000 characters tak ke chunks mein, 150-character overlap ke saath split hota hai. Overlap chunk boundary ke aas-paas ka context bachata hai.
- `sentence-transformers/all-MiniLM-L6-v2` har chunk ka vector (embedding) banata hai.
- ChromaDB collection ka naam `research_papers` hai. Metadata mein paper title, paper ID aur page hota hai, taake jawab source tak trace ho.
- Seed script proposal ke 2 papers aur 8 related papers add karti hai. Script pehle se maujood arXiv IDs skip karti hai; is liye ise dobara chalane par aam tor par duplicate nahi bante.

Paper dhoondhne ke do tareeqe hain: apna PDF upload karna, ya app ke search results se available open-access PDF ko **Add to library** karna. Search result ka sirf metadata milne se paper ChromaDB mein index nahi hota; usay library mein add karna ya upload karna hota hai.

## 4. Search aur library retrieval mein farq

- **Search mode:** arXiv/Semantic Scholar se paper ke titles, authors, years aur links dhoondta hai. Search result apne aap full paper evidence nahi hota.
- **Answer/summarize:** indexed library ke passages use karta hai; yeh modes external search karke paper auto-download nahi karte.
- **Compare/literature review:** library dekhta hai; evidence kam ho to relevant open-access papers search karke add aur retrieve karne ki koshish kar sakta hai. Compare ke liye kam az kam 2, literature review ke liye kam az kam 3 papers ka evidence chahiye.
- Semantic Scholar kabhi unauthenticated request ko rate-limit kar sakta hai. Aisi surat mein arXiv ya library ka kaam phir bhi mumkin ho sakta hai, magar warning aa sakti hai.

## 5. Services aur ports

| Hissa | Kaam | Local address |
| --- | --- | --- |
| React frontend | User interface, upload, search, task aur streamed progress | `http://localhost:5173` |
| FastAPI API | PDF processing, agent orchestration aur app endpoints | `http://localhost:8000`; API docs `http://localhost:8000/docs` |
| MLflow | Agent runs, parameters aur metrics ka dashboard | `http://localhost:5000` |
| ChromaDB | Embedded paper chunks aur unki metadata; alag network server nahi | API container ke andar `/app/data/chroma` |
| Gemini | Cloud model jo evidence-based answer likhta hai | Internet API; key backend `.env` mein |
| arXiv / Semantic Scholar | Paper metadata aur supported open-access PDF sources | Internet APIs |

FastAPI ka `/health` endpoint batata hai ke API respond kar rahi hai. Iska “ok” hona yeh sabit nahi karta ke Gemini key sahi hai ya paper library mein documents hain; unhein alag se check karna hota hai.

## 6. Docker aur VS Code ka rishta

- Docker Desktop Docker Engine chalata hai; Compose us Engine ko services banane aur unhein aapas mein connect karne ke instructions deta hai.
- VS Code terminal mein `docker compose ...` likhna sirf Docker CLI command chalana hai. CLI Docker Engine se baat karta hai; Docker Engine compose file ke mutabiq API, frontend aur MLflow containers start karta hai.
- **Container** har service ka apna isolated runtime hai. Teen containers ka matlab teen cloud servers nahi; ek hi PC par teen alag packaged processes hain.
- Frontend container browser ke liye port 5173 expose karta hai. API port 8000 expose karti hai. MLflow port 5000 expose karta hai. Containers andar se service names (jaise `mlflow:5000`) se ek doosre tak pahunchte hain.
- Docker image recipe se banti hai: backend ki `backend/Dockerfile`, frontend ki `frontend/Dockerfile`, aur MLflow ki `backend/Dockerfile.mlflow`.
- `docker compose up -d` pehle se built images se containers start karta hai aur terminal ko prompt wapas de deta hai. `--build` image dobara banata hai; har roz iski zaroorat nahi hoti jab tak code/dependency/Dockerfile badla na ho.

## 7. Data kahan rehta hai aur restart par kya hota hai

| Data | Container path | Compose storage |
| --- | --- | --- |
| ChromaDB database, uploaded PDFs aur embedding model cache | `/app/data` | `app_data` |
| MLflow database aur artifacts | `/app/mlruns` | `mlflow_data` |

Compose named volumes container ke bahar Docker manage karta hai. Is liye `docker compose stop` ke baad aur aam tor par `docker compose down` ke baad bhi papers rehte hain. **`docker compose down -v` mat chalana** jab tak volumes aur unka data delete karna maqsad na ho.

App code folder mein `backend/data` na dikhna normal hai: running Docker setup ka Chroma data `app_data` volume ke andar hai. API container `/app/data/chroma` par wohi volume dekhta hai.

## 8. MLflow kya record karta hai

MLflow har research task ka experiment run save karta hai. Ismein selected mode, Gemini model, embedding model, chunk settings, plan/tool-call info, evidence/paper counts, final status aur citation-check metrics aa sakte hain. Isse yeh dekhne mein madad milti hai ke agent ne kya kiya; yeh jawab sahi hone ki guarantee nahi deta.

MLflow alag service hai kyunki uska dashboard, run database aur artifacts ka apna role hai. API run ke waqt `http://mlflow:5000` par tracking bhejti hai. MLflow band ho to research task logging fail ho sakti hai; is liye normal demo mein teenon services chalao.

## 9. `.env` aur API key

- `GEMINI_API_KEY` backend ko Gemini se connect karti hai. Isay frontend code, README ya public GitHub mein nahi rakhna; local project root ki `.env` file mein rakho.
- `.env.example` sirf sample settings hai; asli key usmein nahi dalni.
- `APP_ACCESS_PASSWORD` optional local access code hai. Public demo mode mein app isay lazmi aur kam az kam 24 characters ka mangti hai.
- Gemini/Hugging Face ki warning ka matlab alag ho sakta hai: Hugging Face warning embedding model download rate limits ki hai; woh Gemini key error nahi.

## 10. Rozana run, check aur stop

Docker Desktop kholne ke baad VS Code PowerShell mein:

```powershell
cd "D:\Backup\Downloads\Documents\8th Semester Fall 2026\ML OPS and Model Deployment\AI Research Assistant Agent"
docker compose up -d
docker compose ps
```

Phir `http://localhost:5173` kholo. Agar paper count ya MLflow dekhna ho to UI ka Paper Library aur `http://localhost:5000` kholo. API ke liye `http://localhost:8000/docs` hai.

Seeding/evaluation ke kaam:

```powershell
# Library mein indexed papers ki tadaad
docker compose exec api python -c "from app.rag import list_indexed_papers; print('Papers:', len(list_indexed_papers()))"

# Seed script dobara chalana zaroori ho tab; existing arXiv IDs skip hote hain
docker compose exec api python -u scripts/seed_proposal_papers.py

# Retrieval golden-set evaluation
docker compose exec api python evaluation/evaluate_retrieval.py
```

Normal stop aur restart:

```powershell
docker compose stop
docker compose up -d
```

Seed ke waqt agar process `137` exit de, uska matlab aksar memory pressure hota hai. MLflow ko temporary rokna memory free kar sakta hai; seed ke baad use phir start karo:

```powershell
docker compose stop mlflow
docker compose exec api python -u scripts/seed_proposal_papers.py
docker compose start mlflow
```

## 11. Project files ka naqsha

```text
frontend/                       React/Vite interface aur uska Dockerfile
backend/app/main.py             FastAPI routes, upload, task streaming, MLflow logging
backend/app/agent.py            Agent workflow, tools, mode aur citations
backend/app/rag.py              PDF text, chunks, embeddings, ChromaDB retrieval
backend/app/papers.py           arXiv / Semantic Scholar search
backend/app/llm.py              Gemini API calls aur retry/fallback
backend/scripts/seed_proposal_papers.py  Starter papers ko index karne ka script
backend/evaluation/             Golden queries aur retrieval evaluation
docker-compose.yml              Local 3-service setup, ports, health checks, volumes
Dockerfile                      Hugging Face Docker Space ka single-container setup
docs/                           Demo, development, deployment aur proposal guides
```

Local Compose mein API, frontend aur MLflow alag containers hain. Root `Dockerfile` public Hugging Face Docker Space ke liye UI aur API ko ek container mein build karta hai. Hosted MLflow ka setup local dashboard se mukhtalif hai; public deploy abhi account setup aur host limitations par depend karta hai. Deployment instructions [deployment.md](deployment.md) mein hain.

## 12. Project ki hadain

- Indexed paper library se bahar ke claims par bharosa nahi karna; evidence panel aur cited pages check karna.
- 10 starter papers demo ko chalane ke liye hain, har research topic cover karne ke liye nahi. User apne topic ke papers upload/add kar sakta hai.
- Retrieval evaluation score chhote golden set par hai; usay har topic ke liye answer accuracy ka saboot na samjho.
- Internet, Gemini API/key, arXiv rate limits aur machine memory se performance mutasir ho sakti hai.
- Docker local storage computer par hai; hosted deployment ke liye alag persistent storage configure karni hoti hai.
