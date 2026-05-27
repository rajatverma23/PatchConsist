import fitz
from django.core.files.base import ContentFile
from django.core.files.storage import default_storage
from manuscripts.models import ManuscriptImage

def extract_pdf_pages(manuscript):
    """
    Reads a PDF manuscript file, renders each page as an image using PyMuPDF (fitz),
    and creates a ManuscriptImage object for each page.
    """
    pdf_path = manuscript.file.path
    
    try:
        # Open PDF
        doc = fitz.open(pdf_path)
        
        for index in range(len(doc)):
            page_num = index + 1
            page = doc.load_page(index)
            
            # Render page to a pixmap (image)
            pix = page.get_pixmap(dpi=150)
            img_bytes = pix.tobytes("png")
            
            # Create content file
            filename = f"manuscript_{manuscript.id}_page_{page_num}.png"
            content_file = ContentFile(img_bytes, name=filename)
            
            # Create ManuscriptImage
            ManuscriptImage.objects.create(
                manuscript=manuscript,
                page_number=page_num,
                image=content_file
            )
            
        doc.close()
        return True
    except Exception as e:
        print(f"Error extracting PDF: {str(e)}")
        # If extraction fails, we can log it or raise
        raise e
