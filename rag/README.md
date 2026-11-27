# RAG

Cada ejercicio es una carpeta independiente con sus documentos y su código:

```
rag/
  ejercicio_01/            # renombrar con el tema, p. ej. 01_faq_pdf
    docs/                  # documentos fuente que el RAG va a consultar (pdf, md, txt)
    rag.ipynb              # notebook / scripts del ejercicio
    vectorstore/           # índice de embeddings (se regenera, no se sube a git)
  ejercicio_02/
    ...
```

- `docs/` es la "base de conocimiento" del ejercicio: lo que se trocea, se convierte en embeddings y se recupera.
- `vectorstore/` se puede volver a generar a partir de `docs/`, por eso está en `.gitignore`.
