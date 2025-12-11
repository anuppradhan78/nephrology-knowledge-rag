#!/usr/bin/env python3
"""
Validate the sample nephrology documents dataset
"""
import json
import os

def validate_dataset():
    """Validate the dataset structure and content"""
    
    # Load master JSON file
    with open('data/sample_documents.json', 'r') as f:
        documents = json.load(f)
    
    print(f"Master JSON contains {len(documents)} documents")
    
    # Count specialties and evidence levels
    specialties = {}
    evidence_levels = {}
    
    for doc in documents:
        specialty = doc['specialty']
        evidence_level = doc['evidence_level']
        
        specialties[specialty] = specialties.get(specialty, 0) + 1
        evidence_levels[evidence_level] = evidence_levels.get(evidence_level, 0) + 1
    
    print("\nSpecialty Distribution:")
    for specialty, count in specialties.items():
        print(f"  {specialty}: {count} documents")
    
    print("\nEvidence Level Distribution:")
    for level, count in evidence_levels.items():
        print(f"  {level}: {count} documents")
    
    # Validate individual files exist
    print("\nValidating individual document files:")
    missing_files = []
    
    for doc in documents:
        doc_id = doc['id']
        # Generate expected filename
        title_slug = doc['title'].lower().replace(' ', '_').replace(':', '').replace(',', '')
        if len(title_slug) > 50:
            title_slug = title_slug[:50]
        
        # Check if individual file exists (using actual filenames)
        individual_files = [
            f"data/{doc_id}_ckd_classification.json",
            f"data/{doc_id}_hemodialysis_access.json",
            f"data/{doc_id}_kidney_transplant.json",
            f"data/{doc_id}_diabetic_nephropathy.json",
            f"data/{doc_id}_peritoneal_dialysis.json",
            f"data/{doc_id}_acute_kidney_injury.json",
            f"data/{doc_id}_hyperkalemia.json",
            f"data/{doc_id}_living_donor.json",
            f"data/{doc_id}_cvd_dialysis.json",
            f"data/{doc_id}_pkd.json",
            f"data/{doc_id}_ckd_mbd.json",
            f"data/{doc_id}_dialysis_infections.json",
            f"data/{doc_id}_immunosuppression.json",
            f"data/{doc_id}_glomerulonephritis.json",
            f"data/{doc_id}_xenotransplantation.json"
        ]
        
        # Find the matching file
        found = False
        for filename in individual_files:
            if os.path.exists(filename):
                print(f"  ✓ {filename}")
                found = True
                break
        
        if not found:
            missing_files.append(doc_id)
    
    if missing_files:
        print(f"\nMissing individual files for: {missing_files}")
    else:
        print("\n✓ All individual document files found")
    
    # Validate required fields
    required_fields = ['id', 'title', 'content', 'publication_date', 'specialty', 
                      'evidence_level', 'source_url', 'authors', 'journal', 'doi', 'word_count']
    
    print("\nValidating document structure:")
    for i, doc in enumerate(documents):
        missing_fields = [field for field in required_fields if field not in doc]
        if missing_fields:
            print(f"  Document {i+1} missing fields: {missing_fields}")
        else:
            print(f"  ✓ Document {i+1} ({doc['id']}) has all required fields")
    
    print(f"\n✓ Dataset validation complete!")
    print(f"Total documents: {len(documents)}")
    print(f"Specialties: {len(specialties)}")
    print(f"Evidence levels: {len(evidence_levels)}")

if __name__ == "__main__":
    validate_dataset()