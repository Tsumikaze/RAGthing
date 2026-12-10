# Wie die RAG-Pipeline funktioniert (Erklärung auf Deutsch)

RAG heißt *Retrieval-Augmented Generation*: Das Modell beantwortet eine Frage nicht aus dem Gedächtnis, sondern bekommt vorher die passenden Textstellen aus meinen Dokumenten mitgeliefert.

Zwei Phasen:

1. **Einlesen** (`python -m rag.ingest`) – einmal pro Dokument
2. **Fragen** (`python -m rag.ask`) – bei jeder Frage

---

## Phase 1: Einlesen

### 1. Lesen (`rag/ingest.py`)
Liest `.txt`, `.md` und `.pdf`. Bei PDFs holt `pypdf` den Text aus jeder Seite.

### 2. Zerlegen / Chunking (`rag/chunking.py`)
Der Text wird in Stücke von **max. 800 Zeichen** zerlegt, mit **150 Zeichen Überlappung**.

- **Warum zerlegen?** Ein Embedding fasst die Bedeutung eines Textes in einem Vektor zusammen. Ein ganzes Handbuch in einem Vektor ist zu ungenau. Ein paar Absätze sind konkret genug, um zu einer Frage zu passen.
- **Warum an Absätzen?** Ich trenne zuerst an Leerzeilen, damit zusammengehörende Sätze im selben Stück bleiben. Nur wenn ein Absatz zu lang ist, wird er geteilt – bevorzugt an einem Satzende.
- **Warum Überlappung?** Wenn die Antwort genau an der Grenze zwischen zwei Stücken steht, ist sie so trotzdem in einem Stück vollständig.
- **Trade-off:** Kleine Stücke = genauere Suche, aber weniger Zusammenhang. Große Stücke = mehr Zusammenhang, aber ungenauere Suche und mehr Text für das Modell. 800/150 ist ein Startwert, den ich in Phase 4 mit Tests optimieren will.

### 3. Embeddings (`rag/llm.py`)
Jedes Stück wird über LiteLLM an `nomic-embed-text` geschickt. Zurück kommt ein **Vektor mit 768 Zahlen**, der die Bedeutung beschreibt. Texte mit ähnlicher Bedeutung haben ähnliche Vektoren – auch wenn sie andere Wörter verwenden.

### 4. Speichern (`rag/db.py`)
In Postgres mit **pgvector**, Tabelle `chunks`: Quelldatei, Position, Text, Vektor.
- **HNSW-Index:** macht die Ähnlichkeitssuche schnell, auch bei vielen Stücken (sucht *ungefähr* die nächsten Nachbarn statt alle zu vergleichen).
- **Neu einlesen ersetzt:** Wird eine Datei nochmal eingelesen, werden ihre alten Stücke zuerst gelöscht – keine Duplikate.

## Phase 2: Fragen (`rag/ask.py`)

1. Die Frage wird mit demselben Modell in einen Vektor umgewandelt.
2. pgvector sucht die **4 Stücke mit der kleinsten Kosinus-Distanz** (0 = gleiche Bedeutung).
3. Die Stücke werden nummeriert als Kontext in den Prompt gepackt.
4. `local-chat` (qwen2.5:3b) bekommt die Anweisung: *nur aus dem Kontext antworten, Quellen als [1], [2] angeben, sonst „weiß ich nicht“ sagen*. Das reduziert Halluzinationen.
5. **Temperatur 0.1:** niedrig, weil das Modell Fakten wiedergeben und nicht kreativ sein soll.

## Warum LiteLLM dazwischen?
Mein Code kennt nur `local-chat` und `local-embed`. Welches Modell dahinter läuft (Ollama, vLLM, ein Cloud-Modell), steht nur in `litellm/config.yaml`. Backend wechseln = eine Config-Änderung, kein Code.

**Achtung:** Wenn man das Embedding-Modell wechselt, muss man alles neu einlesen – Vektoren aus verschiedenen Modellen sind nicht vergleichbar (und haben oft eine andere Länge).

## Tests
- `tests/test_chunking.py`: Stücke halten die Maximalgröße ein, nichts geht verloren, Überlappung stimmt.
- `tests/test_pipeline.py`: ganzer Ablauf mit echter Datenbank, aber einem Fake-Embedding statt Ollama – so laufen die Tests schnell und ohne GPU.

## Was als Nächstes kommt (Phase 4)
- Ein Testset aus Fragen + erwarteten Quellen, um zu messen, ob die richtigen Stücke gefunden werden.
- Experimente: Chunk-Größe, **Hybrid-Suche** (Vektor + klassische Stichwortsuche, hilft z. B. bei Produktnummern), **Reranking** (ein zweites Modell sortiert die gefundenen Stücke nochmal nach Relevanz).
