# Sample Nephrology Documents Dataset

This directory contains a curated collection of 15 sample nephrology documents for testing the Phase 3A Nephrology Knowledge RAG system.

## Dataset Overview

- **Total Documents**: 15
- **Format**: JSON files with structured metadata
- **Content**: Comprehensive nephrology literature covering key clinical areas
- **Word Count Range**: 156-234 words per document

## Specialty Distribution

### Nephrology (7 documents)
- Chronic Kidney Disease Classification
- Diabetic Nephropathy
- Acute Kidney Injury
- Hyperkalemia Management
- Polycystic Kidney Disease
- Mineral and Bone Disorders
- Glomerulonephritis

### Dialysis (4 documents)
- Hemodialysis Access (Arteriovenous Fistulas)
- Peritoneal Dialysis
- Cardiovascular Disease in Dialysis
- Infection Prevention in Hemodialysis

### Transplant (4 documents)
- Kidney Transplantation Protocols
- Living Donor Transplantation
- Immunosuppression Minimization
- Xenotransplantation

## Evidence Level Distribution

- **Systematic Review**: 6 documents
- **RCT (Randomized Controlled Trial)**: 4 documents
- **Cohort Study**: 5 documents

## File Structure

### Master File
- `sample_documents.json` - Complete dataset in single JSON array

### Individual Documents
- `doc_001_ckd_classification.json` - CKD staging and management
- `doc_002_hemodialysis_access.json` - AVF creation and maintenance
- `doc_003_kidney_transplant.json` - Transplant outcomes and protocols
- `doc_004_diabetic_nephropathy.json` - Diabetes-related kidney disease
- `doc_005_peritoneal_dialysis.json` - PD patient selection and outcomes
- `doc_006_acute_kidney_injury.json` - AKI recognition and management
- `doc_007_hyperkalemia.json` - Potassium management in CKD
- `doc_008_living_donor.json` - Living donor evaluation and follow-up
- `doc_009_cvd_dialysis.json` - Cardiovascular risk in dialysis patients
- `doc_010_pkd.json` - Polycystic kidney disease genetics and treatment
- `doc_011_ckd_mbd.json` - Mineral bone disorders in CKD
- `doc_012_dialysis_infections.json` - Infection control in dialysis centers
- `doc_013_immunosuppression.json` - Transplant immunosuppression strategies
- `doc_014_glomerulonephritis.json` - Glomerular disease classification
- `doc_015_xenotransplantation.json` - Future of organ transplantation

## Metadata Schema

Each document contains the following fields:

```json
{
  "id": "unique_document_identifier",
  "title": "Document title",
  "content": "Full text content (150-250 words)",
  "publication_date": "YYYY-MM-DD",
  "specialty": "nephrology|dialysis|transplant",
  "evidence_level": "systematic_review|RCT|cohort_study",
  "source_url": "https://example.com/source",
  "authors": ["Author 1", "Author 2"],
  "journal": "Journal Name",
  "doi": "DOI identifier",
  "word_count": 150
}
```

## Usage

This dataset is designed for:

1. **Document Ingestion Testing** - Load documents into PostgreSQL with PGVector
2. **Chunking Algorithm Validation** - Test document segmentation (200-400 token chunks)
3. **Embedding Generation** - Create vector representations using OpenAI API
4. **Hybrid Search Testing** - Validate BM25 + vector similarity search
5. **Metadata Filtering** - Test specialty, evidence level, and date filtering
6. **Parent Document Retrieval** - Verify chunk-to-document relationships

## Sample Queries for Testing

### By Specialty
- "What are the treatment options for stage 4 CKD?" (nephrology)
- "How do you manage arteriovenous fistula complications?" (dialysis)
- "What are the risks of living kidney donation?" (transplant)

### By Evidence Level
- "Show me systematic reviews on kidney disease management"
- "Find RCT data on transplant outcomes"
- "What cohort studies exist on dialysis complications?"

### By Date Range
- "Recent publications from 2023 on nephrology"
- "Studies published after 2022 on transplantation"

## Quality Assurance

- All documents contain realistic medical content
- Metadata is consistent and properly formatted
- Word counts are verified and appropriate for chunking
- Publication dates span 2022-2023 for recency testing
- Author names and journal information are realistic
- DOI format follows standard conventions

This dataset provides comprehensive coverage of nephrology topics while maintaining manageable size for POC development and testing.