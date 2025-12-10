try:
    import PyPDF2
    
    pdf_path = 'diagnostics-13-02392.pdf'
    with open(pdf_path, 'rb') as file:
        reader = PyPDF2.PdfReader(file)
        total_pages = len(reader.pages)
        print(f"Total pages: {total_pages}\n")
        
        # Extract text from all pages
        full_text = ""
        for i in range(total_pages):
            page_text = reader.pages[i].extract_text()
            full_text += f"\n\n{'='*60}\nPAGE {i+1}\n{'='*60}\n\n{page_text}"
        
        # Save to file for easier reading
        with open('pdf_content.txt', 'w', encoding='utf-8') as out:
            out.write(full_text)
        
        print("PDF content extracted to pdf_content.txt")
        
        # Search for JOA-related content
        print("\n" + "="*60)
        print("SEARCHING FOR JOA-RELATED CONTENT:")
        print("="*60)
        
        keywords = ['jellyfish', 'JOA', 'optimization', 'algorithm', 'feature selection', 
                   'hyperparameter', 'normalization', 'scaling']
        
        for keyword in keywords:
            count = full_text.lower().count(keyword.lower())
            if count > 0:
                print(f"{keyword}: found {count} times")
                
except ImportError:
    print("PyPDF2 not installed. Installing...")
    import subprocess
    subprocess.run(['pip', 'install', 'PyPDF2'], check=True)
    print("Please run the script again.")
except Exception as e:
    print(f"Error: {e}")
