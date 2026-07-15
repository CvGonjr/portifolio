# Aula 1 — RAG: Busca Híbrida com Reranking e Citações

> Projeto do portfólio: um sistema de RAG sobre documentos internos que combina
> busca densa (vetorial) e esparsa (full-text), reordena os resultados com um
> reranker cross-encoder e gera respostas com **citações rastreáveis** até a fonte.
> Roda 100% local (Ollama) ou via API (Anthropic/OpenAI), trocável por variável de ambiente.

---

## Como usar este documento

Cada módulo tem quatro partes fixas:

1. **Conceito** — o *porquê* antes do *como*.
2. **Code-along** — o código, explicado em blocos.
3. **Exercício** — uma pequena alteração que você faz sozinho.
4. **✅ Checkpoint** — um comando que você roda. Só avance quando a saída bater.

Não pule checkpoint. Se algo quebrar, é nele que a gente conserta antes de empilhar a próxima camada.

---

# Parte 0 — Planejamento

## O que você vai entregar

Ao final da aula, um serviço FastAPI com dois endpoints principais:

- `POST /ingest` — lê documentos da pasta `data/`, fatia em *chunks*, gera *embeddings* e grava no Postgres.
- `POST /query` — recebe uma pergunta e devolve `{ resposta, citações, latência }`.

A resposta vem com marcadores `[1]`, `[2]`… que apontam para os trechos exatos que a embasaram. Isso é o diferencial de portfólio: não é só "um chatbot com PDF", é um sistema **auditável**.

## Pré-requisitos

- Python 3.10+ e `venv`
- Docker e Docker Compose (para o Postgres + pgvector)
- VS Code
- Opcional para rodar local: Ollama instalado com um modelo baixado (ex.: `ollama pull llama3.1`)

## Decisões de projeto (e por quê)

| Decisão | Alternativa | Por que esta escolha |
|---|---|---|
| Busca **híbrida** (densa + esparsa) | Só vetorial | Vetorial erra em siglas, códigos, nomes próprios e termos exatos. Full-text cobre esse ponto cego. |
| **RRF** para fundir resultados | Somar scores normalizados | RRF não exige normalizar escalas diferentes; é robusto e tem 1 só parâmetro. |
| **Reranker** cross-encoder | Confiar no ranking da fusão | O cross-encoder lê pergunta + trecho juntos e acerta muito mais a relevância fina do top-k. |
| **pgvector** no Postgres | Banco vetorial dedicado | Você já mantém um Postgres; full-text e vetorial no mesmo lugar simplifica a busca híbrida. |
| **multilingual-e5-large** | modelos só em inglês | Seus documentos são em português. O e5 multilíngue é forte em PT. |
| Switch de LLM por env | Hard-code um provider | Você desenvolve grátis no Ollama e troca para API só quando precisa, sem mexer no código. |

---

# Parte 1 — Arquitetura

## Visão lógica

```
INGESTÃO                                  CONSULTA
--------                                  --------
documentos (data/)                        pergunta do usuário
   │                                          │
   ▼                                          ├─────────────┬───────────────┐
chunking (com overlap)                        ▼             ▼               │
   │                                  busca densa     busca esparsa         │
   ▼                                  (pgvector,       (tsvector,           │
embeddings e5 "passage:"               cosseno)        ts_rank, BM25-like)  │
   │                                        │             │                 │
   ▼                                        └──── RRF ─────┘                 │
Postgres                                          │                         │
 ├─ chunks.embedding  (vector 1024)               ▼                         │
 └─ chunks.content_tsv (tsvector GIN)        candidatos (top ~20)           │
                                                  │                         │
                                                  ▼                         │
                                            reranker cross-encoder          │
                                                  │                         │
                                                  ▼                         │
                                            top-N (ex.: 5)                  │
                                                  │                         │
                                                  ▼                         │
                                       contexto numerado [1]..[N] ──────────┘
                                                  │
                                                  ▼
                                       LLM (Ollama | Anthropic | OpenAI)
                                                  │
                                                  ▼
                                       resposta + citações [n] → fonte
```

## Modelo de dados

Duas tabelas. `documents` guarda a fonte; `chunks` guarda os pedaços com o vetor e o índice full-text.

## Estrutura de pastas

```
rag-hibrido/
├── docker-compose.yml
├── .env.example
├── requirements.txt
├── sql/
│   └── schema.sql
├── data/                 # seus documentos de teste (.txt, .md, .pdf)
└── src/
    ├── __init__.py
    ├── config.py         # lê o .env
    ├── db.py             # conexão Postgres + pgvector
    ├── embeddings.py     # e5 (prefixos passage/query)
    ├── chunking.py       # fatiamento com overlap
    ├── ingest.py         # pipeline de ingestão
    ├── search.py         # densa + esparsa + RRF
    ├── rerank.py         # cross-encoder
    ├── llm.py            # switch de provider
    ├── rag.py            # orquestra: query → resposta + citações
    └── api.py            # FastAPI
```

---

# Módulo 1 — Fundamentos de RAG e setup

## Conceito

### O problema que o RAG resolve

Um LLM guarda conhecimento de duas formas. A primeira é **paramétrica**: o que ficou "compactado" nos pesos durante o treino. Esse conhecimento tem três defeitos estruturais:

1. **Tem data de validade.** O modelo só sabe o que existia até o corte de treino. Sua política interna que mudou ontem não está lá.
2. **Não é auditável.** Quando o modelo afirma algo, você não tem como apontar *de onde* ele tirou aquilo. O fato e a invenção saem com a mesma confiança — é isso que chamamos de **alucinação**.
3. **É caro de atualizar.** Reescrever conhecimento paramétrico significa re-treinar ou fazer fine-tuning, o que custa GPU, dados rotulados e tempo. E você teria que repetir isso a cada mudança.

O RAG ataca os três de uma vez introduzindo conhecimento **não-paramétrico**: em vez de esperar que a resposta esteja "dentro" do modelo, você a **busca** numa base externa (seus documentos) no momento da pergunta e entrega os trechos encontrados como contexto. O modelo deixa de ser a *fonte da verdade* e passa a ser um *redator* que sintetiza o material que você forneceu.

Isso muda tudo: atualizar conhecimento vira **inserir um documento** (não re-treinar), a resposta passa a ter **proveniência** (você sabe quais trechos a embasaram) e o risco de alucinação cai porque o modelo é instruído a responder só com base no que recebeu.

### As duas fases

Todo sistema RAG tem dois tempos, e eles acontecem em momentos diferentes:

- **Indexação (offline):** roda quando você adiciona documentos. Fatia o texto, transforma cada pedaço numa representação buscável e guarda no banco. É feito uma vez por documento.
- **Consulta (online):** roda a cada pergunta. Recupera os pedaços mais relevantes, monta o contexto e chama o LLM.

A indexação é onde você "prepara o terreno"; a consulta é onde a qualidade aparece para o usuário.

### Por que retrieval é quase tudo

Existe uma assimetria que define a engenharia de RAG: **um bom LLM não conserta um retrieval ruim, mas um retrieval ruim arruína qualquer LLM.** Se você entrega o trecho errado, o modelo tem duas saídas, ambas ruins — dizer que não sabe (quando a informação existia) ou inventar para preencher a lacuna.

Por isso é útil separar as falhas em duas categorias na hora de depurar:

- **Falha de recuperação:** o trecho certo nem chegou ao contexto. Problema de chunking, embedding ou busca. (A maioria dos erros mora aqui.)
- **Falha de geração:** o trecho certo estava no contexto, mas o modelo ignorou, resumiu errado ou alucinou em cima. Problema de prompt ou de modelo.

A aula inteira investe pesado na primeira categoria — busca híbrida (Módulo 3) e reranking (Módulo 4) — porque é onde está o maior retorno por esforço.

### Vocabulário que você vai usar o tempo todo

- **Embedding:** um vetor de números (aqui, 1024 dimensões) que representa o *significado* de um texto. Textos parecidos ficam próximos nesse espaço. É o que permite buscar por sentido, não por palavra.
- **Chunk:** um pedaço de documento tratado como unidade de busca. Você não indexa "o documento", indexa seus chunks.
- **Espaço vetorial / similaridade:** a geometria onde os embeddings vivem. "Buscar" é encontrar os vetores mais próximos do vetor da pergunta.

### Por que Postgres + pgvector

A busca híbrida precisa de duas capacidades: similaridade vetorial **e** busca textual exata. O `pgvector` adiciona o tipo `vector` e operadores de distância ao Postgres, que já faz full-text nativamente. Manter as duas no mesmo banco evita sincronizar dois sistemas e deixa a fusão (Módulo 3) trivial — é tudo SQL na mesma tabela.

## Code-along

Crie o projeto e o ambiente:

```bash
mkdir rag-hibrido && cd rag-hibrido
python -m venv .venv && source .venv/bin/activate
mkdir -p src sql data
touch src/__init__.py
```

`requirements.txt`:

```
fastembed
psycopg2-binary
pgvector
python-dotenv
fastapi
uvicorn[standard]
httpx
pypdf
anthropic
openai
```

```bash
pip install -r requirements.txt
```

`docker-compose.yml` (sobe o Postgres já com a extensão pgvector e roda o schema na primeira vez):

```yaml
services:
  db:
    image: pgvector/pgvector:pg16
    environment:
      POSTGRES_USER: rag
      POSTGRES_PASSWORD: rag
      POSTGRES_DB: ragdb
    ports:
      - "5432:5432"
    volumes:
      - pgdata:/var/lib/postgresql/data
      - ./sql/schema.sql:/docker-entrypoint-initdb.d/schema.sql
volumes:
  pgdata:
```

`sql/schema.sql`:

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id          BIGSERIAL PRIMARY KEY,
    source      TEXT NOT NULL,
    title       TEXT,
    created_at  TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id           BIGSERIAL PRIMARY KEY,
    document_id  BIGINT REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index  INT NOT NULL,
    content      TEXT NOT NULL,
    page         INT,
    embedding    vector(1024),
    content_tsv  tsvector GENERATED ALWAYS AS (to_tsvector('portuguese', content)) STORED
);

CREATE INDEX IF NOT EXISTS chunks_embedding_idx
    ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_idx
    ON chunks USING gin (content_tsv);
```

Repare em duas coisas: `vector(1024)` casa com a dimensão do e5-large, e `content_tsv` é uma **coluna gerada** — o Postgres mantém o índice full-text sozinho, em português, sem você precisar atualizar nada.

`.env.example` (copie para `.env`):

```
DATABASE_URL=postgresql://rag:rag@localhost:5432/ragdb
EMBEDDING_MODEL=intfloat/multilingual-e5-large
EMBEDDING_DIM=1024
RERANKER_MODEL=jinaai/jina-reranker-v2-base-multilingual
LLM_PROVIDER=ollama
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=llama3.1
ANTHROPIC_API_KEY=
ANTHROPIC_MODEL=claude-haiku-4-5-20251001
OPENAI_API_KEY=
OPENAI_MODEL=gpt-4o-mini
TOP_K_DENSE=20
TOP_K_SPARSE=20
RRF_K=60
TOP_N_RERANK=5
```

`src/config.py`:

```python
import os
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://rag:rag@localhost:5432/ragdb")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-large")
EMBEDDING_DIM   = int(os.getenv("EMBEDDING_DIM", "1024"))
RERANKER_MODEL  = os.getenv("RERANKER_MODEL", "jinaai/jina-reranker-v2-base-multilingual")

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")  # ollama | anthropic | openai

OLLAMA_HOST  = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
ANTHROPIC_MODEL   = os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL   = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

TOP_K_DENSE  = int(os.getenv("TOP_K_DENSE", "20"))
TOP_K_SPARSE = int(os.getenv("TOP_K_SPARSE", "20"))
RRF_K        = int(os.getenv("RRF_K", "60"))
TOP_N_RERANK = int(os.getenv("TOP_N_RERANK", "5"))
```

`src/db.py`:

```python
import psycopg2
from pgvector.psycopg2 import register_vector
from src.config import DATABASE_URL


def get_connection():
    conn = psycopg2.connect(DATABASE_URL)
    register_vector(conn)  # ensina o psycopg2 a falar "vector" com o Postgres
    return conn
```

Suba o banco:

```bash
cp .env.example .env
docker compose up -d
```

## Exercício

Sem olhar o schema: por que `content_tsv` usa `'portuguese'` e não `'english'`? O que mudaria na busca esparsa se ficasse em inglês? (Dica: *stemming* e *stop words*.)

## ✅ Checkpoint 1

```bash
docker compose exec db psql -U rag -d ragdb -c "\dx" -c "\dt"
```

Você deve ver a extensão `vector` instalada e as tabelas `documents` e `chunks`. Cole a saída para eu validar antes de seguir.

---

# Módulo 2 — Chunking e indexação

## Conceito

### Por que fatiar, afinal

Você não indexa documentos inteiros por dois motivos concretos. Primeiro, **granularidade da busca**: se um documento de 30 páginas vira um único vetor, esse vetor é uma média borrada de 30 assuntos — ele "casa um pouco" com tudo e "casa bem" com nada. Buscar pedaços menores faz o trecho certo se destacar. Segundo, **orçamento de contexto**: você vai colar os trechos recuperados no prompt do LLM, e há um limite de tokens. Pedaços menores deixam você incluir mais fontes relevantes no mesmo espaço.

Existe uma tensão aqui que você vai calibrar para sempre:

- **Chunk grande** preserva contexto (a ideia completa fica junta), mas **dilui o sinal** — o vetor representa muitos assuntos e a similaridade fica imprecisa.
- **Chunk pequeno** dá um sinal afiado (cada vetor é sobre uma coisa só), mas **fragmenta a ideia** — a resposta pode exigir dois pedaços que ficaram separados, e o contexto necessário para entender o trecho se perde.

Não existe tamanho ótimo universal; depende do seu material. Para prosa em português, ~800–1000 caracteres é um ponto de partida sensato. Na Aula 2 (Evals) você vai *medir* o impacto do tamanho do chunk em vez de chutar.

### Estratégias de chunking

Da mais simples à mais sofisticada:

1. **Tamanho fixo:** corta a cada N caracteres. Simples e rápido, mas corta no meio de frases.
2. **Recursivo / por separadores (o que usamos):** tenta quebrar em fronteiras naturais — parágrafo, depois linha, depois frase, depois espaço — respeitando um teto de tamanho. É o melhor custo-benefício.
3. **Semântico:** quebra onde o *assunto* muda (medindo a distância entre embeddings de frases vizinhas). Mais caro, ganho marginal na maioria dos casos.
4. **Estrutural:** usa a estrutura do documento (títulos de Markdown, seções) como fronteiras. Excelente quando o documento é bem organizado.

### O papel do overlap

Sem sobreposição, uma frase que cai exatamente na fronteira entre dois chunks fica mutilada nos dois. O **overlap** (~150 caracteres) faz o fim de um chunk repetir no começo do próximo, garantindo que nenhuma ideia de fronteira fique órfã. O preço é redundância (você armazena e embedda um pouco a mais); o ganho é não perder informação nas costuras.

### O que é realmente um embedding

Um embedding é um vetor de 1024 números que posiciona o texto num espaço de alta dimensão. O treino do modelo arruma esse espaço para que **proximidade geométrica signifique proximidade de sentido**. "Cancelar assinatura" e "encerrar contrato" caem perto mesmo sem compartilhar palavras.

A métrica que usamos para medir essa proximidade é a **similaridade de cosseno**: o cosseno do ângulo entre dois vetores. Ela ignora o tamanho dos vetores e olha só a *direção* — o que importa é "para onde o significado aponta", não "quão intenso é". Cosseno 1 = mesma direção (idênticos em sentido); 0 = sem relação; -1 = opostos. O e5 é treinado para que cosseno seja a métrica certa, e é por isso que no Módulo 3 o índice usa `vector_cosine_ops`.

### O modelo e5 e o detalhe dos prefixos

O `multilingual-e5-large` pertence a uma família treinada para **busca assimétrica**: a pergunta (curta, interrogativa) e o documento (longo, declarativo) são objetos linguisticamente diferentes, e o modelo aprendeu a aproximá-los **com a ajuda de prefixos**. Durante o treino, todo documento vinha como `"passage: ..."` e toda consulta como `"query: ..."`.

Se você omite os prefixos, o modelo opera num regime que não viu no treino. Não dá erro — esse é o perigo. A busca continua "funcionando", só que com qualidade pior, e você não tem como saber sem medir. É um dos bugs mais comuns e mais silenciosos de RAG em português. Por isso o `embeddings.py` injeta os prefixos sempre.

### Indexação: por que não comparar com todos

Comparar o vetor da pergunta com *todos* os chunks (busca exata) é O(n) — tolerável com mil chunks, inviável com milhões. A solução é **ANN (Approximate Nearest Neighbors)**: estruturas que encontram "quase os mais próximos" muito mais rápido, abrindo mão de uma fração mínima de precisão (*recall*).

O pgvector oferece dois índices ANN:

- **HNSW** (o que usamos): um grafo navegável em camadas. *Recall* alto, busca rápida, construção mais lenta e mais memória. É a escolha padrão hoje.
- **IVFFlat:** particiona o espaço em listas e só busca nas mais próximas. Constrói rápido, usa menos memória, mas exige você definir o número de listas e costuma ter *recall* um pouco menor.

O trade-off central de ANN é sempre **velocidade × recall**: índices aproximados podem deixar passar um vizinho verdadeiro de vez em quando. Para RAG isso quase nunca importa, porque o reranking (Módulo 4) corrige a ordem fina depois.

## Code-along

`src/chunking.py`:

```python
def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    text = text.strip()
    if not text:
        return []
    chunks, start, n = [], 0, len(text)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:  # tenta quebrar em fronteira natural, não no meio da palavra
            window = text[start:end]
            for sep in ("\n\n", "\n", ". ", " "):
                idx = window.rfind(sep)
                if idx != -1 and idx > chunk_size * 0.5:
                    end = start + idx + len(sep)
                    break
        chunks.append(text[start:end].strip())
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]
```

`src/embeddings.py`:

```python
from functools import lru_cache
from fastembed import TextEmbedding
from src.config import EMBEDDING_MODEL


@lru_cache(maxsize=1)
def _model() -> TextEmbedding:
    return TextEmbedding(model_name=EMBEDDING_MODEL)


def embed_passages(texts: list[str]) -> list[list[float]]:
    prefixed = [f"passage: {t}" for t in texts]
    return [emb.tolist() for emb in _model().embed(prefixed)]


def embed_query(text: str) -> list[float]:
    return next(_model().embed([f"query: {text}"])).tolist()
```

`src/ingest.py`:

```python
import sys
import pathlib
from src.db import get_connection
from src.chunking import chunk_text
from src.embeddings import embed_passages

SUPPORTED = {".txt", ".md", ".pdf"}


def load_file(path: pathlib.Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def ingest_path(path_str: str = "data") -> int:
    path = pathlib.Path(path_str)
    files = [path] if path.is_file() else sorted(path.glob("**/*"))
    files = [f for f in files if f.suffix.lower() in SUPPORTED]

    conn = get_connection()
    cur = conn.cursor()
    total = 0
    for f in files:
        chunks = chunk_text(load_file(f))
        if not chunks:
            continue
        cur.execute(
            "INSERT INTO documents (source, title) VALUES (%s, %s) RETURNING id",
            (str(f), f.stem),
        )
        doc_id = cur.fetchone()[0]
        embeddings = embed_passages(chunks)
        for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            cur.execute(
                "INSERT INTO chunks (document_id, chunk_index, content, embedding) "
                "VALUES (%s, %s, %s, %s)",
                (doc_id, i, chunk, emb),
            )
        total += len(chunks)
        print(f"  {f.name}: {len(chunks)} chunks")
    conn.commit()
    cur.close()
    conn.close()
    print(f"OK: {total} chunks ingeridos.")
    return total


if __name__ == "__main__":
    ingest_path(sys.argv[1] if len(sys.argv) > 1 else "data")
```

Coloque 2–3 arquivos `.txt`/`.md`/`.pdf` em `data/` (em português, sobre um tema que você conheça — fica mais fácil avaliar as respostas depois).

> **Nota:** na primeira execução o `fastembed` baixa o modelo e5-large (~1 GB). É uma vez só.

## Exercício

Mude `chunk_size` para 400 e rode a ingestão num documento. Olhe quantos chunks saíram. Depois volte para 900. Qual a relação entre tamanho do chunk e número de chunks — e o que isso faz com custo de embedding e granularidade da busca?

## ✅ Checkpoint 2

```bash
python -m src.ingest data
docker compose exec db psql -U rag -d ragdb -c "SELECT count(*) FROM chunks;"
```

A contagem deve ser maior que zero e bater (aproximadamente) com o total impresso pelo script. Cole as duas saídas.

---

# Módulo 3 — Busca híbrida

## Conceito

### Dois jeitos de buscar, dois pontos cegos

Existem duas famílias de recuperação, e cada uma falha exatamente onde a outra brilha.

**Busca densa (vetorial)** compara o *significado* da pergunta com o significado dos chunks via embeddings. Ela resolve o **problema do descasamento de vocabulário**: o usuário pergunta "como cancelar minha assinatura" e o documento diz "encerramento de contrato" — sem nenhuma palavra em comum, mas mesmo sentido. A densa acha. O ponto cego dela são **termos exatos e raros**: siglas (`CDB`), códigos (`erro 422`), números de artigo (`art. 5º`), nomes próprios, identificadores. Esses tokens aparecem pouco no treino, então seus embeddings são fracos, e a densa "borra" a diferença entre `art. 5º` e `art. 50`.

**Busca esparsa (full-text / lexical)** compara *palavras*. É o mundo do TF-IDF e do BM25. Ela acerta em cheio justamente os termos exatos e raros onde a densa falha — se a sigla está no documento, ela acha. O ponto cego é o oposto: se o usuário e o documento usam palavras diferentes para a mesma coisa, a esparsa não vê relação nenhuma.

A conclusão é direta: **as duas são complementares, não concorrentes.** A busca híbrida não escolhe uma; roda as duas e funde os resultados, herdando a força de cada uma e cobrindo os dois pontos cegos.

### A intuição do BM25 / full-text

A busca esparsa pontua um documento por uma pergunta combinando duas ideias:

- **TF (term frequency):** quanto mais vezes o termo da busca aparece no documento, mais relevante — com retornos decrescentes (10 ocorrências não valem 10× uma).
- **IDF (inverse document frequency):** termos raros na coleção valem mais que termos comuns. "Contrato" discrimina pouco se aparece em todo documento; "rescisão" discrimina muito.

O Postgres faz isso via `tsvector` (o documento já tokenizado, com *stemming* e remoção de *stop words* em português — por isso a config `'portuguese'` importa) e `ts_rank_cd`, que aproxima esse raciocínio e ainda premia proximidade entre os termos. Não é exatamente o BM25 da literatura, mas é da mesma família lexical e resolve o mesmo ponto cego.

### O problema de fundir duas listas

Você termina com duas listas ordenadas. Como combinar? A tentação ingênua é somar os scores. Mas o score de cosseno vive em [0, 1] e o `ts_rank_cd` vive numa escala aberta, sem teto fixo, com distribuição completamente diferente. Somar é comparar laranjas com parafusos — uma das buscas domina a soma só por causa da escala, não da relevância.

Você poderia **normalizar** (min-max, z-score) antes de somar, mas aí entra em um pântano: normalizar por consulta é instável quando há poucos resultados, e a escolha da normalização vira mais um parâmetro para ajustar e quebrar.

### Reciprocal Rank Fusion (RRF)

O RRF mata o problema de raiz: ele **ignora os scores e olha só a posição** (o *rank*) de cada documento em cada lista. A contribuição de uma lista para um documento é:

```
1 / (k + posição)
```

e o score final é a soma dessas contribuições por todas as listas em que o documento aparece. Um chunk bem colocado na densa **e** na esparsa acumula contribuições das duas e sobe; um chunk que só uma lista achou ainda pontua, mas menos.

Por que funciona tão bem:

- **É imune a escala.** Posição 1 é posição 1, não importa se o score era 0,93 ou 17,4. As duas buscas entram em pé de igualdade automaticamente.
- **Tem um único parâmetro, `k`** (tipicamente 60). Ele amortece o peso das primeiras posições: com `k` alto, a diferença entre 1º e 2º lugar fica suave; com `k` baixo, o topo domina. 60 é um padrão robusto da literatura — você raramente precisa mexer.
- **É robusto a *outliers*.** Um score absurdamente alto numa lista não sequestra a fusão, porque só a posição conta.

O preço é que você joga fora a magnitude dos scores (a *intensidade* da relevância, não só a ordem). Na prática, para busca híbrida, a robustez compensa — e o reranking do próximo módulo recupera a precisão fina de qualquer forma.

## Code-along

`src/search.py`:

```python
from src.db import get_connection
from src.embeddings import embed_query
from src.config import TOP_K_DENSE, TOP_K_SPARSE, RRF_K


def dense_search(conn, query: str, k: int = TOP_K_DENSE):
    qvec = embed_query(query)
    cur = conn.cursor()
    cur.execute(
        """
        SELECT c.id, c.content, d.source, d.title, c.chunk_index,
               1 - (c.embedding <=> %s::vector) AS score
        FROM chunks c JOIN documents d ON d.id = c.document_id
        ORDER BY c.embedding <=> %s::vector
        LIMIT %s
        """,
        (qvec, qvec, k),
    )
    rows = cur.fetchall()
    cur.close()
    return rows


def sparse_search(conn, query: str, k: int = TOP_K_SPARSE):
    cur = conn.cursor()
    cur.execute(
        """
        SELECT c.id, c.content, d.source, d.title, c.chunk_index,
               ts_rank_cd(c.content_tsv, plainto_tsquery('portuguese', %s)) AS score
        FROM chunks c JOIN documents d ON d.id = c.document_id
        WHERE c.content_tsv @@ plainto_tsquery('portuguese', %s)
        ORDER BY score DESC
        LIMIT %s
        """,
        (query, query, k),
    )
    rows = cur.fetchall()
    cur.close()
    return rows


def reciprocal_rank_fusion(result_lists, k: int = RRF_K):
    scores, meta = {}, {}
    for results in result_lists:
        for rank, row in enumerate(results):
            cid = row[0]
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
            meta[cid] = row
    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [
        {
            "id": cid, "content": meta[cid][1], "source": meta[cid][2],
            "title": meta[cid][3], "chunk_index": meta[cid][4], "rrf_score": s,
        }
        for cid, s in fused
    ]


def hybrid_search(query: str):
    conn = get_connection()
    dense = dense_search(conn, query)
    sparse = sparse_search(conn, query)
    conn.close()
    return reciprocal_rank_fusion([dense, sparse])
```

O operador `<=>` do pgvector é **distância** de cosseno; `1 - distância` vira similaridade só para você ler. O `ORDER BY ... <=>` é o que usa o índice HNSW.

## Exercício

Rode a busca com uma sigla ou código exato que esteja nos seus documentos (ex.: um número de artigo). Compare os top-5 de `dense_search` e de `sparse_search` separadamente. Em qual a sigla aparece melhor posicionada?

## ✅ Checkpoint 3

Crie um teste rápido `try_search.py`:

```python
from src.search import hybrid_search

for r in hybrid_search("SUA PERGUNTA AQUI")[:5]:
    print(round(r["rrf_score"], 4), "|", r["title"], "|", r["content"][:80])
```

```bash
python try_search.py
```

Devem sair 5 linhas ordenadas por `rrf_score` decrescente. Cole a saída.

---

# Módulo 4 — Reranking

## Conceito

### Bi-encoder vs. cross-encoder: a diferença que importa

Tudo neste módulo se explica por uma distinção de arquitetura.

A busca densa do Módulo 3 usa um **bi-encoder**: a pergunta é codificada num vetor, cada chunk é codificado num vetor, **separadamente**, e você compara os dois por cosseno. A consequência é que o embedding de um chunk é calculado **sem nunca ter visto a pergunta** — na verdade, é calculado lá na ingestão, muito antes de qualquer pergunta existir. Por isso é rápido (você pré-computa todos os vetores e guarda no índice), mas é **lossy**: comprimir um trecho inteiro num único vetor fixo, sem saber o que vão perguntar, joga fora nuance. O modelo precisa adivinhar de antemão o que será relevante.

O reranker é um **cross-encoder**: ele recebe **pergunta e chunk juntos, no mesmo input**, e processa os dois com atenção cruzada — cada token da pergunta pode "olhar" cada token do trecho. Em vez de produzir vetores para comparar, ele produz diretamente **uma nota de relevância** daquele par. Como nada é pré-computado e a interação é total, ele captura relações finas que o bi-encoder perde ("este trecho responde *esta* pergunta específica?"). O preço é que ele é **caro**: você precisa rodar o modelo uma vez para *cada* par pergunta-trecho, e não dá para pré-computar nada (a pergunta só existe em tempo de consulta).

Resumindo o trade-off:

| | Bi-encoder (busca) | Cross-encoder (rerank) |
|---|---|---|
| Codifica pergunta e doc | Separados | Juntos |
| Pré-computável | Sim (no índice) | Não |
| Velocidade | Rápido (milhões de docs) | Lento (dezenas de docs) |
| Precisão de relevância | Boa | Excelente |
| Vê a pergunta ao codificar o doc | Não | Sim |

### O padrão recuperar-depois-reordenar

Como você combina "rápido mas grosseiro" com "preciso mas caro"? Em dois estágios, cada um com um objetivo diferente:

1. **Estágio de recall (busca híbrida):** varre o banco inteiro, barato, com a meta de **não deixar o trecho certo de fora**. Você nem se importa muito com a ordem aqui; importa que o bom candidato esteja em algum lugar do top-20. Recall é a palavra de ordem.
2. **Estágio de precisão (rerank):** pega só esses ~20 candidatos e gasta o cross-encoder caro neles, com a meta de **colocar o melhor no topo**. Precisão é a palavra de ordem.

É a mesma lógica de uma triagem seguida de entrevista: você filtra centenas de currículos rápido e barato, depois entrevista a fundo só os finalistas. Rodar o cross-encoder no banco inteiro seria entrevistar todo mundo — inviável.

### Por que reranquear só ~20

Pura aritmética de latência. O cross-encoder custa uma passada do modelo por par. Reordenar 20 candidatos são 20 passadas — milissegundos. Reordenar 100 mil chunks seriam 100 mil passadas a cada pergunta — inaceitável. O número de candidatos (`TOP_K`) é, portanto, um botão de **qualidade × latência**: mais candidatos dão mais chance de o trecho certo estar entre eles (recall ↑), mas custam mais rerank (latência ↑). Na Aula 2 você vai medir esse ponto em vez de chutar.

### O que a nota do reranker significa

O score do cross-encoder é uma medida de **relevância da pergunta para aquele trecho específico**, calibrada pelo modelo. Você não a interpreta em termos absolutos (não é "73% relevante"); ela serve para **ordenar** — quanto maior, mais relevante em relação aos outros candidatos daquela mesma consulta. É por isso que, no código, ela só é usada para `sorted(...)` e para cortar o top-N.

> Para documentos em português, prefira um reranker multilíngue (como o jina v2). Um reranker treinado só em inglês ainda ordena algo, mas perde qualidade no seu material — pelo mesmo motivo dos embeddings: o modelo rende melhor no idioma em que foi treinado.

## Code-along

`src/rerank.py`:

```python
from functools import lru_cache
from fastembed import TextCrossEncoder
from src.config import RERANKER_MODEL, TOP_N_RERANK


@lru_cache(maxsize=1)
def _reranker() -> TextCrossEncoder:
    return TextCrossEncoder(model_name=RERANKER_MODEL)


def rerank(query: str, candidates: list[dict], top_n: int = TOP_N_RERANK) -> list[dict]:
    if not candidates:
        return []
    docs = [c["content"] for c in candidates]
    scores = list(_reranker().rerank(query, docs))
    for c, s in zip(candidates, scores):
        c["rerank_score"] = float(s)
    return sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)[:top_n]
```

> **Se o modelo `jina-reranker-v2-base-multilingual` não estiver disponível na sua versão do fastembed**, troque `RERANKER_MODEL` no `.env` por `Xenova/ms-marco-MiniLM-L-6-v2` (mais leve, inglês, mas funciona para validar o pipeline). Liste os suportados com:
> ```python
> from fastembed import TextCrossEncoder
> print([m["model"] for m in TextCrossEncoder.list_supported_models()])
> ```

## Exercício

Pegue uma pergunta onde o top-1 da fusão (Módulo 3) estava mais ou menos. Rode o rerank e veja se o trecho realmente relevante subiu para o topo. O reranking mudou a ordem?

## ✅ Checkpoint 4

Atualize `try_search.py`:

```python
from src.search import hybrid_search
from src.rerank import rerank

q = "SUA PERGUNTA AQUI"
top = rerank(q, hybrid_search(q))
for r in top:
    print(round(r["rerank_score"], 4), "|", r["title"], "|", r["content"][:80])
```

```bash
python try_search.py
```

Devem sair `TOP_N_RERANK` linhas (5 por padrão), agora ordenadas por `rerank_score`. Cole a saída.

---

# Módulo 5 — Geração com citações rastreáveis

## Conceito

### Grounding: a regra do jogo muda aqui

Até agora o trabalho foi de recuperação. Neste módulo o LLM entra — mas com um papel deliberadamente limitado. A ideia central é o **grounding** (ancoragem): a resposta deve se apoiar *exclusivamente* nos trechos recuperados, não no conhecimento paramétrico do modelo. Você está trocando "responda o que você sabe" por "responda o que está aqui, e só isso".

A propriedade que você quer maximizar tem nome: **faithfulness** (fidelidade) — o grau em que cada afirmação da resposta é sustentada pelo contexto fornecido. Uma resposta pode ser *fluente* e *plausível* e ainda assim infiel, se o modelo completou lacunas com invenção. Faithfulness é uma das métricas centrais que você vai medir na Aula 2; aqui você a constrói por design.

### O prompt como contrato

O prompt de sistema funciona como um contrato com três cláusulas, e cada uma combate um modo de falha específico:

1. **"Responda apenas com base nos trechos."** Desliga o conhecimento paramétrico, reduzindo alucinação.
2. **"Se não estiver nos trechos, diga que não encontrou."** Dá ao modelo uma saída honesta. Sem essa cláusula, o instinto do modelo é sempre produzir *alguma* resposta — e é aí que ele inventa. Permitir explicitamente o "não sei" é uma das instruções mais eficazes contra alucinação.
3. **"Cite com [n]."** Força a rastreabilidade e, de quebra, melhora a fidelidade: um modelo que precisa apontar a fonte de cada afirmação tende a se manter mais colado ao texto.

Vale entender que isso *reduz* alucinação, não a elimina. O modelo pode citar a fonte errada ou extrapolar mesmo instruído. Por isso a Aula 2 existe: o que não se mede, não se controla.

### Como o contexto numerado vira citação rastreável

O mecanismo é simples e elegante. Você monta o contexto como uma lista **numerada** de trechos — `[1]`, `[2]`, … — e cada número está associado, no seu código, a um chunk concreto (com `source` e `chunk_index`). O modelo é instruído a citar usando esses mesmos números. Quando ele responde "...conforme a política de reembolso [2]", você já tem o mapa: `[2]` → aquele arquivo, aquele chunk. A citação deixa de ser decorativa e vira um ponteiro auditável de volta ao documento original.

Note que a numeração que você apresenta ao modelo é a ordem **pós-rerank** (do mais para o menos relevante). O modelo nunca vê IDs de banco nem caminhos de arquivo — só os números — o que mantém o prompt limpo e o mapeamento sob seu controle no código.

### Por que isolar o provider atrás de uma função

O `llm.py` esconde *qual* LLM está sendo usado atrás de uma única função `generate(...)`. Esse é o padrão de **camada de abstração / inversão de dependência**: o resto do sistema depende de uma *interface* ("me dê uma resposta para este prompt"), não de uma *implementação* (Anthropic vs. OpenAI vs. Ollama).

O valor prático é direto para o seu fluxo: você desenvolve de graça no Ollama local, e quando quer testar com um modelo de API, troca **uma variável de ambiente** — nenhuma linha de `rag.py`, `search.py` ou `api.py` muda. Trocar de fornecedor, comparar qualidade entre modelos ou cair para um fallback se um provider sair do ar vira configuração, não refatoração. É também o tipo de decisão de arquitetura que pega bem num portfólio, porque mostra que você pensou em acoplamento.

### Uma nota sobre orçamento de contexto

Você está injetando `TOP_N` trechos no prompt. Cada trecho custa tokens, e há um limite por chamada. É outra razão para o reranking importar: como você confia na ordem pós-rerank, pode incluir poucos trechos (5, não 50) e ainda ter alta chance de o trecho certo estar entre eles — contexto enxuto, mais barato, mais rápido e com menos ruído para o modelo se distrair.

## Code-along

`src/llm.py`:

```python
from src.config import (
    LLM_PROVIDER, OLLAMA_HOST, OLLAMA_MODEL,
    ANTHROPIC_API_KEY, ANTHROPIC_MODEL,
    OPENAI_API_KEY, OPENAI_MODEL,
)


def generate(system_prompt: str, user_prompt: str) -> str:
    provider = LLM_PROVIDER.lower()
    if provider == "ollama":
        return _ollama(system_prompt, user_prompt)
    if provider == "anthropic":
        return _anthropic(system_prompt, user_prompt)
    if provider == "openai":
        return _openai(system_prompt, user_prompt)
    raise ValueError(f"LLM_PROVIDER desconhecido: {provider}")


def _ollama(system_prompt: str, user_prompt: str) -> str:
    import httpx
    resp = httpx.post(
        f"{OLLAMA_HOST}/api/chat",
        json={
            "model": OLLAMA_MODEL,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        },
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"]


def _anthropic(system_prompt: str, user_prompt: str) -> str:
    from anthropic import Anthropic
    client = Anthropic(api_key=ANTHROPIC_API_KEY)
    msg = client.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=1024,
        system=system_prompt,
        messages=[{"role": "user", "content": user_prompt}],
    )
    return msg.content[0].text


def _openai(system_prompt: str, user_prompt: str) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=OPENAI_API_KEY)
    resp = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return resp.choices[0].message.content
```

`src/rag.py`:

```python
from src.search import hybrid_search
from src.rerank import rerank
from src.llm import generate

SYSTEM_PROMPT = (
    "Você é um assistente que responde APENAS com base nos trechos fornecidos. "
    "Cite as fontes usando marcadores [n] que correspondem aos trechos numerados. "
    "Se a resposta não estiver nos trechos, diga claramente que não encontrou a "
    "informação. Nunca invente fatos nem fontes."
)


def build_context(passages: list[dict]) -> str:
    return "\n\n".join(
        f"[{i}] (fonte: {p['title']}) {p['content']}"
        for i, p in enumerate(passages, start=1)
    )


def answer(query: str) -> dict:
    candidates = hybrid_search(query)
    top = rerank(query, candidates)
    context = build_context(top)
    user_prompt = (
        f"Trechos:\n{context}\n\n"
        f"Pergunta: {query}\n\n"
        "Responda em português, citando os trechos usados com [n]."
    )
    text = generate(SYSTEM_PROMPT, user_prompt)
    citations = [
        {
            "marker": f"[{i}]",
            "source": p["source"],
            "title": p["title"],
            "chunk_index": p["chunk_index"],
            "rerank_score": p.get("rerank_score"),
        }
        for i, p in enumerate(top, start=1)
    ]
    return {"answer": text, "citations": citations}
```

## Exercício

Faça uma pergunta cuja resposta **não** esteja nos seus documentos. O modelo respeitou a regra de dizer que não encontrou, ou alucinou? Se alucinou, reforce a instrução no `SYSTEM_PROMPT`.

## ✅ Checkpoint 5

Garanta o provider no `.env` (`LLM_PROVIDER=ollama` e o modelo baixado, ou uma chave de API e o provider correspondente). Então:

```python
from src.rag import answer
import json
print(json.dumps(answer("SUA PERGUNTA AQUI"), ensure_ascii=False, indent=2))
```

A saída deve ter `answer` com marcadores `[n]` e uma lista `citations`. Cole o JSON.

---

# Módulo 6 — API FastAPI + medição

## Conceito

### Por que uma camada de API

Até aqui você tem funções Python soltas. Transformá-las num serviço HTTP não é firula — é o que separa um script de um *sistema*. Uma API te dá três coisas: uma **fronteira clara** (o mundo externo fala com você por um contrato bem definido, sem importar seus módulos internos), **deployabilidade** (qualquer front-end, outro serviço ou um `curl` consegue consumir) e **independência de linguagem** (o consumidor não precisa ser Python). Para o portfólio, um endpoint que outra pessoa chama e recebe resposta com citações vale muito mais que um notebook.

O FastAPI ainda te dá validação automática de entrada (via Pydantic) e documentação interativa de graça em `/docs` — útil para demonstrar o projeto.

### Stateless por padrão

Cada requisição ao `/query` é **independente**: ela carrega tudo que precisa (a pergunta) e não depende de chamadas anteriores. Esse desenho *stateless* é o que torna o serviço fácil de escalar (qualquer réplica atende qualquer requisição) e fácil de raciocinar. O estado que existe — os documentos indexados — mora no Postgres, não no processo da API. Guarde essa separação "estado no banco, lógica sem estado": ela vai voltar quando você plugar o cache da Aula 5.

### A anatomia da latência

Quando você medir o `latency_ms`, vale saber **onde** o tempo é gasto, porque é isso que você vai otimizar depois. Um `/query` soma, em ordem:

1. **Embedding da pergunta** — uma passada de bi-encoder. Rápido (poucos ms).
2. **Busca densa + esparsa** — duas queries no Postgres com índice. Rápido.
3. **Reranking** — `TOP_K` passadas de cross-encoder. Custo moderado, cresce com o número de candidatos.
4. **Geração do LLM** — a chamada ao modelo. **Quase sempre domina o total**, especialmente via API (latência de rede + tempo de geração token a token).

A lição: o gargalo de um RAG raramente é a busca; é a geração. É exatamente por isso que a Aula 5 ataca a camada de LLM com **cache semântico** — se uma pergunta semelhante já foi respondida, você devolve a resposta cacheada e pula o passo 4 inteiro.

### Medir certo: média engana

Reportar a latência *média* esconde os casos ruins. O padrão da indústria é olhar **percentis**: o **p50** (mediana — a experiência típica) e o **p95** (o usuário azarado — 5% das requisições são piores que isso). Uma média baixa com p95 alto significa que, de vez em quando, alguém espera muito. Por ora você mede uma requisição de cada vez; guarde o conceito de percentil, porque é a linguagem em que se fala de desempenho de verdade — e é o que você vai usar para provar, na Aula 5, que o cache cortou a latência.

## Code-along

`src/api.py`:

```python
import time
from fastapi import FastAPI
from pydantic import BaseModel
from src.rag import answer
from src.ingest import ingest_path

app = FastAPI(title="RAG Híbrido")


class Query(BaseModel):
    question: str


class IngestReq(BaseModel):
    path: str = "data"


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ingest")
def ingest(req: IngestReq):
    total = ingest_path(req.path)
    return {"status": "ok", "chunks": total}


@app.post("/query")
def query(q: Query):
    t0 = time.perf_counter()
    result = answer(q.question)
    result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return result
```

Suba o servidor:

```bash
uvicorn src.api:app --reload --port 8000
```

Teste:

```bash
curl -s -X POST localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "SUA PERGUNTA AQUI"}' | python -m json.tool
```

## Exercício

Adicione ao retorno do `/query` o campo `provider` (qual LLM respondeu) e `num_candidates` (quantos candidatos a fusão gerou antes do rerank). É telemetria simples que ajuda no debug e fica ótima no README.

## ✅ Checkpoint 6 — entregável final

1. `GET /health` retorna `{"status":"ok"}`.
2. `POST /ingest` popula o banco (`chunks` > 0).
3. `POST /query` devolve `answer` com `[n]`, `citations` e `latency_ms`.

Cole a resposta do `curl` do `/query`. Com isso, o projeto do portfólio está completo e rodando.

---

# Encerramento

## Checklist do portfólio

- [ ] Busca híbrida (densa + esparsa) com fusão RRF
- [ ] Reranking com cross-encoder
- [ ] Respostas com citações rastreáveis até a fonte
- [ ] Switch local/API por variável de ambiente
- [ ] API FastAPI com medição de latência
- [ ] README explicando arquitetura e decisões de projeto

## Ganchos para as próximas aulas

- **Aula 2 (Evals):** vamos gerar test sets a partir de perguntas reais e medir *faithfulness* e relevância deste RAG — fechando o ciclo "construir → medir".
- **Aula 5 (LLMOps):** o cache semântico vai atacar a `latency_ms` que você acabou de medir aqui.

> Quando terminar o Checkpoint 6, me avise para começarmos a **Aula 2 — Evals**.
