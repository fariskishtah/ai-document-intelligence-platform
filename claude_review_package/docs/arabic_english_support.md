# Arabic-English Support

The platform supports Arabic, English, and mixed Arabic-English documents and questions.

## Language Detection

`language_utils.py` detects Arabic, English, mixed, or unknown text using Unicode script counts. The UI shows detected question language after each answer.

## Arabic Normalization

Arabic text is normalized before indexing and querying:

- Alef forms are normalized to `ا`.
- Alef maqsura is normalized to yaa.
- Hamza variants on waw/yaa are normalized.
- Tatweel is removed.
- Arabic diacritics are removed.
- Whitespace is normalized.

## Multilingual Embeddings

The default local model is:

`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

The older English model remains supported through environment variables.

## Response Language

The frontend supports:

- Auto
- Arabic
- English

Auto uses the dominant language of the question.

## Limitations

- Rule-based Arabic normalization does not replace domain-specific stemming.
- BM25 tokenization is Unicode-aware but not a full Arabic morphological analyzer.
- Higher quality Arabic answers require a multilingual LLM.

