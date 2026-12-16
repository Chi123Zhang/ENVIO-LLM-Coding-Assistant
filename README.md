# ENVIO LLM Coding Assistant and ORCCA Research Workspace

One Streamlit application supports two public health research workflows. **ENVIO** processes qualitative interviews and compares model-assigned codes with human annotations. **ORCCA** reconstructs county-level implementation measures, checks their source records, and runs exploratory analyses of implementation and overdose mortality.

## Start here

| Workspace | What you can do on the public site | Open |
| --- | --- | --- |
| **ENVIO** | Explore the coding, question answering, and summary interface. Hosted OpenAI calls are disabled. | [ENVIO](https://expression-4wfrtnmolvi6ksdsst2h3c.streamlit.app/) |
| **ORCCA Workflow · H3** | Load the supplied synthetic project, inspect data coverage, retrieve source evidence, and export a review. | [H3 Workflow](https://expression-4wfrtnmolvi6ksdsst2h3c.streamlit.app/ORCCA_Workflow) |
| **ORCCA H1d** | Upload compatible Tracker and REDCap workbooks. Add meeting PDFs to search for dated implementation evidence. | [H1d](https://expression-4wfrtnmolvi6ksdsst2h3c.streamlit.app/ORCCA_H1d) |
| **ORCCA H5** | Upload the Tracker, dictionary, and CDC mortality tables for annual and monthly comparisons. | [H5](https://expression-4wfrtnmolvi6ksdsst2h3c.streamlit.app/ORCCA_H5) |
| **ORCCA H2b** | Run the synthetic county-month example and download the results. | [H2b](https://expression-4wfrtnmolvi6ksdsst2h3c.streamlit.app/ORCCA_H2b) |

Use files you are authorized to process on the public site. The H1d and H5 pages retain files and calculated outputs in the current Streamlit session. Original-source uploads for H3 and H2b require an authorized research environment. Download the reports you need before ending the session.

## ENVIO · Qualitative coding and evaluation

ENVIO was developed in Columbia University's Social Intervention Group and AI for Social Good and Society research environment. Its codebook covers environmental barriers, social support, healthcare access, stigma, and mental health in implementation-science interviews.

### From transcript to coded segments

1. **Prepare the source.** Upload a text-bearing PDF, DOCX, or TXT file. A human-coded CSV can supply the reference segments for a matched comparison.
2. **Run coding.** The application sends five segments per coding batch. With contextual retrieval enabled, the search query uses the preceding, current, and following batches when available. BM25 and FAISS dense search provide candidates for cross-encoder reranking. The default embedding and reranking models are `all-MiniLM-L6-v2` and `ms-marco-MiniLM-L-6-v2`.
3. **Review and export.** Inspect the segment-level codes and rationales. With aligned human labels, compare category-level F1 and Cohen's κ and run a paired RAG versus no-RAG comparison. The coding workflow exports JSON, CSV, PDF, and a ZIP archive. Optional LDA topic modeling supports exploratory synthesis.

Question answering and summarization use the retrieval corpus and provide source citations. The expression layer can organize answers for general, program management, engineering, or business readers. Evaluate the evidence behind an answer and the way it is presented as separate parts of the workflow.

### Reported benchmark

The paired pilot used 79 human-coded segments from one interview. Values below are macro averages across the five codes. [Aggregate benchmark CSV](evaluation/llm_vs_human/rag_vs_no_rag_macro_comparison.csv)

| Coding condition | Macro F1 | Macro Cohen's κ |
| --- | ---: | ---: |
| No RAG | 0.5446 | 0.4585 |
| RAG | 0.5961 | 0.5090 |
| Absolute change | +0.0515 | +0.0505 |

These are descriptive differences on a single interview against its reference annotations. Generalization across interviews and coders requires a larger evaluation with independent annotations. Multi-interview thematic synthesis was a separate exploratory exercise.

## ORCCA · Implementation and overdose outcomes

The ORCCA workspace applies the Opioid-overdose Reduction Continuum of Care Approach from the HEALing Communities Study. The Tracker distinguishes overdose education and naloxone distribution (OEND), medications for opioid use disorder (MOUD), and safer prescribing. The application reads version-specific REDCap definitions before deriving county and county-month measures. [ORCCA study methods](https://pubmed.ncbi.nlm.nih.gov/33091842/)

### Analysis modules and inputs

| Module | Input files | Analysis and outputs |
| --- | --- | --- |
| **H1d · Rollout timing** | Tracker, REDCap dictionary, and optional county- and date-labelled meeting PDFs | Compares the share of OEND strategies started early, time to 90% of peak deployment, and documented starts after approval. Provides county-level Spearman correlations, exact permutation tests for supported sample sizes, Holm adjustment for the exploratory endpoints, and downloadable figures. Meeting search provides page-linked evidence for start-date review. |
| **H3 · Attendance, implementation, and mortality** | Tracker, dictionary, CDC annual and monthly tables, attendance CSVs, and optional supporting documents | Aligns counties to action-plan approval. The rank analysis relates attendance in months 1–3, new OEND starts in months 4–6, and death counts in months 7–9. It reports first-link sensitivity to attendance estimates and feasible mortality ranks under count suppression. Separate county-month models estimate exploratory indirect associations from observed attendance. |
| **H5 · Mortality by early rollout** | Tracker, dictionary, and CDC annual table. Add the monthly table for the monthly model. | Compares annual mortality rate changes and estimates the difference in post-approval changes between early-start groups. The monthly negative binomial model uses a population offset, county effects, a background trend, and count intervals with annual constraints. Outputs include rate ratios, uncertainty intervals, p-values, and window and county sensitivity checks. |
| **H2b · Fatal overdoses with no recorded opioid involvement** | Tracker, dictionary, and a county-month outcome CSV containing lower and upper death-count bounds and population | Relates active strategies in the previous calendar month to the defined outcome with interval Poisson regression, county effects, and a calendar trend. Reports an estimated rate ratio and approximate delete-one-county jackknife uncertainty. |

For original-source work, use the Tracker workbook with `orcca_tracker_v2` and `Sheet1`, and the REDCap workbook with `ORCCAT_DD`. The mortality reader accepts compatible UTF-8 CSV/TSV or XLSX exports, including tab-delimited CDC exports saved with an `.xls` extension. Check the source query, endpoint definition, population denominator, and suppression rules before interpreting estimates. [H3 input roles](docs/H3_INPUT_ROLES.md) · [H2b input schema](orcca_audit/h2b.py)

### Evidence retrieval and review

- **Keep provenance with each result.** Workbook checks retain source rows and field references. Text retrieval returns supporting passages with page or line locations and input hashes where available.
- **Use retrieval to investigate discrepancies.** BM25 and hybrid search rank source passages. In H1d, repeated queries can reuse PDF parses and search results within the session. The timing figure measures that reuse.
- **Separate observed values, estimates, and corrections.** Suppressed counts enter supported analyses as intervals. Attendance estimates are flagged as a sensitivity analysis. An accepted source-based correction requires an explicit review decision.

The **Data review**, **Evidence and completion**, and **Findings and review** tabs in Workflow link to the supporting review pages. The separately dated public audit compared 136 county-month rows with supplied mortality sources and flagged 64 exposure checks for review under a candidate implementation rule. These figures describe data reconciliation. Interpret the current hypothesis analyses as exploratory associations. [Public audit record](docs/PUBLIC_RESEARCH_SUMMARY.md)

## Run and verify locally

CI uses Python 3.12. Install the dependencies and launch Streamlit from the repository root.

```sh
git clone https://github.com/Chi123Zhang/ENVIO-LLM-Coding-Assistant.git
cd ENVIO-LLM-Coding-Assistant
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

For a local ENVIO run, set `OPENAI_API_KEY` in the server environment before starting the app. Check that your material is authorized for processing by the configured provider. BM25 search and ORCCA's statistical workflows run without an OpenAI key. Dense retrieval needs the embedding and reranking weights available to the application.

For original-source H3 and H2b in an approved local environment, use the server switches `ORCCA_DEPLOYMENT_MODE=local_private` and `ORCCA_ALLOW_PRIVATE_UPLOADS=1` with the loopback address above. These switches belong in a private deployment. [Research access setup](docs/H3_CLOUD_RESEARCH_ACCESS.md)

```sh
python -m pip install pytest
python -m pytest -q
```

The regression suite covers workbook parsing, suppressed counts, model calculations, session isolation, and Streamlit navigation. Tests use fixtures and mocked provider calls. For research runs, record the commit, input checksums, model configuration, and the exported report together. [GitHub Actions workflow](.github/workflows/orcca-audit.yml)

## Code map

| Path | Responsibility |
| --- | --- |
| [`app.py`](app.py), [`pages/`](pages/) | ENVIO entry point and Streamlit research pages |
| [`rag_system.py`](rag_system.py), [`llm_batch_coding.py`](llm_batch_coding.py) | ENVIO retrieval, coding utilities, and batch evaluation |
| [`query_orchestrator.py`](query_orchestrator.py), [`expression_layer.py`](expression_layer.py), [`background_memory.py`](background_memory.py) | Query routing, audience-specific synthesis, and profile context |
| [`orcca_audit/`](orcca_audit/) | ORCCA ingestion, statistical analysis, evidence review, and exports |
| [`evaluation/`](evaluation/), [`tests/`](tests/) | Historical ENVIO evaluation artifacts and software regression fixtures |

## Semester research reports

| Term | Report | Authors |
| --- | --- | --- |
| **Fall 2026** | [ORCCA Research Summary](docs/reports/2026-fall-orcca-summary-chi-zhang.pdf) · individual summary, December 15, 2026 | Chi Zhang |
| **Fall 2026** | [ORCCA Implementation and Overdose Outcomes](docs/reports/2026-fall-orcca-summary-wenze-li-and-chi-zhang.pdf) · joint research summary | Wenze Li and Chi Zhang |
| **Spring 2026** | [ENVIO LLM Coding Assistant](docs/reports/2026-spring-envio-final-report-chi-zhang.pdf) · mentored research final report, May 2026 | Chi Zhang |

## Author and acknowledgements

**Chi (Charlie) Zhang** · M.A. Statistics, Advanced Machine Learning Track, Columbia University.

ENVIO was developed in the Social Intervention Group and AI for Social Good and Society research environment. The ORCCA modules build on the implementation framework of the HEALing Communities Study.
