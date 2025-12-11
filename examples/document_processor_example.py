#!/usr/bin/env python3
"""
Example usage of the DocumentProcessor class.

This example demonstrates how to use the DocumentProcessor to chunk medical
documents for the Nephrology Knowledge RAG system.
"""

import sys
import os
from datetime import date
from uuid import uuid4

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from models import Document
from document_processor import DocumentProcessor, ChunkingStrategy


def create_nephrology_documents():
    """Create sample nephrology documents for demonstration."""
    
    documents = [
        Document(
            id=uuid4(),
            title="Diabetic Nephropathy: Pathophysiology and Treatment",
            content="""
Diabetic nephropathy is a serious complication of diabetes mellitus and represents the leading cause of chronic kidney disease worldwide. The pathophysiology involves multiple interconnected pathways including hyperglycemia-induced oxidative stress, inflammation, and fibrosis.

The earliest clinical manifestation is microalbuminuria, defined as urinary albumin excretion of 30-300 mg/day. This progresses to macroalbuminuria (>300 mg/day) and eventually to declining glomerular filtration rate. Early detection through regular screening is crucial for optimal outcomes.

Treatment strategies focus on glycemic control, blood pressure management, and renin-angiotensin system blockade. ACE inhibitors and ARBs are first-line agents for both blood pressure control and nephroprotection. Target blood pressure is typically <130/80 mmHg in patients with diabetes and CKD.

Newer therapeutic approaches include SGLT2 inhibitors, which have shown significant nephroprotective effects in clinical trials. These agents reduce cardiovascular events and slow progression of kidney disease independent of their glucose-lowering effects.

Lifestyle modifications remain fundamental, including dietary protein restriction, sodium limitation, and weight management. Patient education about medication adherence and self-monitoring is essential for successful long-term management.
""",
            publication_date=date(2023, 3, 15),
            specialty="nephrology",
            evidence_level="systematic_review",
            authors=["Dr. Martinez", "Dr. Chen", "Dr. Williams"],
            journal="Diabetes and Kidney Disease",
            doi="10.1234/dkd.2023.001"
        ),
        
        Document(
            id=uuid4(),
            title="Hemodialysis Access Management: Best Practices",
            content="""
Vascular access is the lifeline for hemodialysis patients and represents a critical component of dialysis care. The three main types of vascular access are arteriovenous fistulas (AVF), arteriovenous grafts (AVG), and central venous catheters (CVC).

Arteriovenous fistulas are considered the gold standard due to their superior patency rates, lower infection risk, and reduced mortality compared to other access types. The "fistula first" initiative emphasizes early referral for fistula creation, ideally when GFR falls below 30 mL/min/1.73m².

Pre-operative vascular mapping using duplex ultrasound is essential for optimal surgical planning. Adequate vessel diameter (artery >2mm, vein >2.5mm) and absence of central venous stenosis are prerequisites for successful fistula creation.

Post-operative care includes protection of the access site, early cannulation training, and regular surveillance for complications. Common complications include thrombosis, stenosis, infection, and steal syndrome. Early detection and intervention can preserve access function and avoid emergency procedures.

Access surveillance programs using flow measurements, pressure monitoring, and regular physical examination can identify problems before access failure occurs. Timely intervention with angioplasty or surgical revision can extend access lifespan significantly.
""",
            publication_date=date(2023, 5, 20),
            specialty="dialysis",
            evidence_level="expert_opinion",
            authors=["Dr. Thompson", "Dr. Rodriguez"],
            journal="Dialysis Access Review",
            doi="10.1234/dar.2023.002"
        ),
        
        Document(
            id=uuid4(),
            title="Kidney Transplantation: Immunosuppression Protocols",
            content="""
Immunosuppressive therapy is fundamental to preventing rejection and ensuring long-term graft survival in kidney transplant recipients. Modern protocols typically employ a combination of induction therapy followed by maintenance immunosuppression.

Induction therapy aims to prevent early acute rejection during the period of highest immunological risk. Common agents include antithymocyte globulin (ATG), alemtuzumab, and basiliximab. The choice depends on recipient risk factors, donor characteristics, and center experience.

Maintenance immunosuppression typically consists of a calcineurin inhibitor (tacrolimus or cyclosporine), an antiproliferative agent (mycophenolate or azathioprine), and corticosteroids. Tacrolimus-based regimens are preferred due to superior efficacy in preventing acute rejection.

Therapeutic drug monitoring is essential for calcineurin inhibitors to maintain efficacy while minimizing toxicity. Target trough levels vary based on time post-transplant, with higher levels required early post-transplant and gradual reduction over time.

Long-term complications of immunosuppression include increased risk of infection, malignancy, cardiovascular disease, and chronic allograft nephropathy. Regular monitoring and risk stratification allow for individualized immunosuppressive protocols to optimize outcomes while minimizing adverse effects.
""",
            publication_date=date(2023, 7, 10),
            specialty="transplant",
            evidence_level="RCT",
            authors=["Dr. Kim", "Dr. Patel", "Dr. Johnson", "Dr. Lee"],
            journal="Transplantation Medicine",
            doi="10.1234/tm.2023.003"
        )
    ]
    
    return documents


def demonstrate_chunking_strategies():
    """Demonstrate different chunking strategies."""
    
    print("Nephrology Knowledge RAG - Document Processor Example")
    print("=" * 60)
    
    # Create sample documents
    documents = create_nephrology_documents()
    
    # Initialize processor with different configurations
    processors = {
        "Standard": DocumentProcessor(chunk_size=300, overlap_size=50),
        "Small Chunks": DocumentProcessor(chunk_size=200, overlap_size=30),
        "Large Chunks": DocumentProcessor(chunk_size=400, overlap_size=75)
    }
    
    for doc_idx, document in enumerate(documents):
        print(f"\n📄 Document {doc_idx + 1}: {document.title}")
        print(f"   Specialty: {document.specialty}")
        print(f"   Evidence Level: {document.evidence_level}")
        print(f"   Word Count: {document.word_count}")
        print(f"   Authors: {', '.join(document.authors)}")
        
        # Test different processor configurations
        for config_name, processor in processors.items():
            print(f"\n   🔧 {config_name} Configuration:")
            print(f"      Chunk Size: {processor.chunk_size} tokens")
            print(f"      Overlap: {processor.overlap_size} tokens")
            
            # Test both chunking strategies
            for strategy in [ChunkingStrategy.FIXED_SIZE, ChunkingStrategy.SEMANTIC]:
                chunks = processor.process_document(document, strategy)
                stats = processor.get_chunk_statistics(chunks)
                
                print(f"\n      📊 {strategy.value.replace('_', ' ').title()} Strategy:")
                print(f"         Total chunks: {stats['total_chunks']}")
                print(f"         Avg tokens per chunk: {stats['avg_tokens_per_chunk']:.1f}")
                print(f"         Token range: {stats['min_tokens']}-{stats['max_tokens']}")
                
                # Show first chunk as example
                if chunks:
                    first_chunk = chunks[0]
                    preview = first_chunk.content[:150].replace('\n', ' ')
                    print(f"         First chunk preview: {preview}...")
        
        print("-" * 60)


def demonstrate_chunk_relationships():
    """Demonstrate parent-child relationships between documents and chunks."""
    
    print("\n🔗 Parent-Child Relationship Demonstration")
    print("=" * 50)
    
    document = create_nephrology_documents()[0]  # Use first document
    processor = DocumentProcessor(chunk_size=250, overlap_size=40)
    
    chunks = processor.process_document(document, ChunkingStrategy.FIXED_SIZE)
    
    print(f"Parent Document ID: {document.id}")
    print(f"Parent Document Title: {document.title}")
    print(f"Total Document Tokens: {processor.count_tokens(document.content)}")
    
    print(f"\nGenerated {len(chunks)} chunks:")
    
    for chunk in chunks:
        print(f"\n  Chunk {chunk.chunk_index}:")
        print(f"    ID: {chunk.id}")
        print(f"    Parent Document ID: {chunk.document_id}")
        print(f"    Token Count: {chunk.token_count}")
        print(f"    Relationship Valid: {chunk.document_id == document.id}")
        
        # Show content boundaries to demonstrate overlap
        content_preview = chunk.content.replace('\n', ' ')[:100]
        print(f"    Content: {content_preview}...")


def demonstrate_token_counting():
    """Demonstrate accurate token counting with tiktoken."""
    
    print("\n🔢 Token Counting Demonstration")
    print("=" * 40)
    
    processor = DocumentProcessor()
    
    test_texts = [
        "Simple sentence.",
        "This is a more complex sentence with medical terminology like nephrology.",
        "Chronic kidney disease (CKD) affects millions of patients worldwide.",
        """Multi-line text with
        various formatting and
        medical terms like glomerular filtration rate (GFR)."""
    ]
    
    for i, text in enumerate(test_texts):
        token_count = processor.count_tokens(text)
        word_count = len(text.split())
        
        print(f"\nText {i + 1}: {text[:50]}{'...' if len(text) > 50 else ''}")
        print(f"  Token count: {token_count}")
        print(f"  Word count: {word_count}")
        print(f"  Tokens per word: {token_count / word_count:.2f}")


def main():
    """Run all demonstrations."""
    
    try:
        # Demonstrate different chunking strategies
        demonstrate_chunking_strategies()
        
        # Demonstrate parent-child relationships
        demonstrate_chunk_relationships()
        
        # Demonstrate token counting
        demonstrate_token_counting()
        
        print("\n" + "=" * 60)
        print("✅ DocumentProcessor demonstration completed successfully!")
        print("\nKey capabilities demonstrated:")
        print("• Fixed-size and semantic chunking strategies")
        print("• Configurable chunk sizes and overlap")
        print("• Parent-child relationship tracking")
        print("• Accurate token counting with tiktoken")
        print("• Chunk statistics and analysis")
        print("• Support for medical document processing")
        
    except Exception as e:
        print(f"\n❌ Demonstration failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()