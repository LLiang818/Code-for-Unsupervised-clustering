# Code-for-Cu-Corrosion-Inhibitor-Discovery  
This repository contains the codes and supporting datasets for the study of copper corrosion inhibitor screening and design. The workflow integrates literature mining using large language models (LLMs), quantum chemical descriptor generation, molecular dimensionality reduction and clustering, candidate selection, and electrochemical data analysis.
The repository provides the structured inhibitor database, molecular descriptor datasets, data preprocessing procedures, clustering configurations, computational environment specifications, and scripts for data analysis and figure generation.
The main scripts and corresponding instructions are provided in the respective directories. Please refer to the README files f

Workflow and Usage

The overall workflow consists of the following steps:

1. Data Normalization: Normalize the molecular descriptor data to ensure that features with different scales are comparable during subsequent analyses.

2. Dimensionality Reduction: Apply dimensionality-reduction methods to transform the normalized high-dimensional molecular descriptors into lower-dimensional representations.

3. Sensitivity Analysis of Dimensionality Reduction: Evaluate the effects of different dimensionality-reduction parameters and random seeds on the resulting low-dimensional representations to assess the robustness of the dimensionality-reduction process.

4. Clustering Analysis: Perform clustering on the reduced-dimensional data using the selected clustering algorithms and optimized parameters to identify groups of structurally similar molecules.

5. Cluster Annotation: Annotate the resulting clusters using the existing copper corrosion inhibitor database by matching known inhibitors to the corresponding molecules. This step enables the identification of inhibitor-enriched clusters and supports the subsequent exploration of potential corrosion inhibitors.


Code-for-LLM-Based-Corrosion-Inhibitor-Literature-Extraction

This repository contains the code and supporting configuration files for LLM-based extraction of corrosion inhibitor information from literature. The workflow integrates HTML article conversion, Markdown text splitting, vector-based retrieval, structured information extraction with Pydantic schemas and LLM chains, XML/TXT table extraction to Excel, and batch data extraction through the Zhipu AI Batch API. The repository provides the main extraction scripts, task and schema definitions, utility functions, IDE project configuration files, and scripts for converting article tables into structured Excel files. The main scripts and corresponding instructions are provided in the respective files and directories.

The overall workflow consists of the following steps:

1. Article Conversion and Text Splitting
Convert HTML articles into Markdown using html2markdown() in tools.py, remove content after the References section, and split the resulting text into overlapping chunks using load_and_split_text() with configurable chunk_size and chunk_overlap.

2. Task and Schema Configuration
Define extraction tasks, Pydantic output models, retrieval queries, and prompt templates in config.py. The configured tasks cover corrosion inhibitor information, corrosion material information, corrosion environment information, and corrosion inhibition efficiency data.

3. Vector Indexing and Retrieval
Build a Chroma vector store from the split text chunks using Zhipu AI embeddings, and retrieve the top relevant chunks for each extraction task through similarity search.

4. Structured LLM Extraction
Use LLMChain and PydanticOutputParser in main.py to extract structured information from the retrieved article fragments. The extraction results are validated against the configured Pydantic models and written to result.jsonl.

5. XML/TXT Table Extraction
Use txt_excel_extractor.py to parse ce:table elements from TXT/XML article files, extract table captions and cell contents, and save each table as a separate Excel worksheet.

6. Batch Extraction from Excel Files
Use extract_excel.py to read all Excel sheets, convert table contents into text, generate JSONL batch requests for the Zhipu AI Batch API, upload the request file, poll the batch task status, and download the extraction results.

7. Configuration Before Running
Fill in the Zhipu AI API key in config.py and extract_excel.py, replace all placeholder paths such as YOUR_OUTPUT_FOLDER, and install the required Python dependencies, including langchain, langchain-community, langchain-text-splitters, langchain-zhipu, chromadb, zhipuai, pandas, jsonlines, html2text, beautifulsoup4, and xlsxwriter. Run main.py for the HTML-based retrieval and extraction workflow, or run txt_excel_extractor.py followed by extract_excel.py for the table-to-Excel and batch extraction workflow.
