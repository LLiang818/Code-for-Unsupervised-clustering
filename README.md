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
