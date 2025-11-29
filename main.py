import streamlit as st
import numpy as np
import cv2
import matplotlib.pyplot as plt
import re
import pytesseract
from pytesseract import Output
from skimage.filters import threshold_local
from PIL import Image
import pandas as pd
from datetime import datetime
import os
from sklearn.feature_extraction.text import TfidfVectorizer
import pickle
import io

# Constants for file names
MASTER_EXCEL_FILE = "invoices_database.xlsx"
MODEL_FILE = "invoice_processor_model.pkl"

# Page configuration
st.set_page_config(
    page_title="Invoice OCR System",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
    }
    .success-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
    }
    .info-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #d1ecf1;
        border: 1px solid #bee5eb;
        color: #0c5460;
    }
    </style>
""", unsafe_allow_html=True)

def load_and_preprocess_image(image):
    """Load and preprocess the image with enhanced preprocessing"""
    # Convert PIL image to numpy array
    image_array = np.array(image)
    
    # Convert RGB to BGR for OpenCV
    if len(image_array.shape) == 3:
        image_array = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
    
    # Resize image if too large for better processing
    height, width = image_array.shape[:2]
    if height > 2000 or width > 2000:
        scale = min(2000/height, 2000/width)
        new_width = int(width * scale)
        new_height = int(height * scale)
        image_array = cv2.resize(image_array, (new_width, new_height), interpolation=cv2.INTER_AREA)

    return image_array

def enhance_image_quality(image):
    """Enhanced image quality improvement for better OCR"""
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Multiple enhancement techniques
    # 1. Denoising
    denoised = cv2.medianBlur(gray, 3)

    # 2. Contrast enhancement using CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    contrast_enhanced = clahe.apply(denoised)

    # 3. Adaptive thresholding
    T = threshold_local(contrast_enhanced, 15, offset=12, method="gaussian")
    binary = (contrast_enhanced > T).astype("uint8") * 255

    # 4. Morphological operations to clean up the image
    kernel = np.ones((2,2), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    return binary, contrast_enhanced, gray

def extract_text_from_image(image):
    """Enhanced text extraction with multiple OCR configurations"""
    configs = [
        r'--oem 3 --psm 6',  # Uniform block of text
        r'--oem 3 --psm 4',  # Single column of text
        r'--oem 3 --psm 3',  # Fully automatic page segmentation
    ]

    best_text = ""
    best_config = ""

    for config in configs:
        try:
            text = pytesseract.image_to_string(image, config=config)
            if len(text) > len(best_text):
                best_text = text
                best_config = config
        except:
            continue

    # Get detailed data with best config
    detailed_data = pytesseract.image_to_data(image, output_type=Output.DICT, config=best_config)

    return best_text, detailed_data

def extract_invoice_number(text):
    """Extract invoice number"""
    patterns = [
        r'Invoice\s*no\s*:?\s*(\d+)',
        r'Invoice\s*#?\s*:?\s*(\d+)',
        r'Invoice\s*Number\s*:?\s*(\d+)',
        r'INV\s*:?\s*(\d+)',
    ]

    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            return matches[0]

    return ""

def extract_date_of_issue(text):
    """Extract date of issue with validation"""
    
    def is_valid_date(date_str):
        """Validate if a string is a realistic date"""
        try:
            for fmt in ['%d-%m-%Y', '%d/%m/%Y', '%m-%d-%Y', '%m/%d/%Y']:
                try:
                    parsed_date = datetime.strptime(date_str, fmt)
                    if 1900 <= parsed_date.year <= 2100:
                        if 1 <= parsed_date.month <= 12 and 1 <= parsed_date.day <= 31:
                            return True
                except ValueError:
                    continue
            return False
        except:
            return False
    
    patterns = [
        r'Date\s*of\s*issue\s*:?\s*(\d{1,2}[/-]\d{1,2}[/-]\d{4})',
        r'Issue\s*Date\s*:?\s*(\d{1,2}[/-]\d{1,2}[/-]\d{4})',
        r'Date\s*:?\s*(\d{1,2}[/-]\d{1,2}[/-]\d{4})',
        r'Invoice\s*Date\s*:?\s*(\d{1,2}[/-]\d{1,2}[/-]\d{4})',
    ]

    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        for match in matches:
            if is_valid_date(match):
                return match

    lines = text.split('\n')
    for i, line in enumerate(lines):
        if re.search(r'\b(date\s*of\s*issue|issue\s*date|invoice\s*date|date)\b', line, re.IGNORECASE):
            search_lines = [line]
            if i + 1 < len(lines):
                search_lines.append(lines[i + 1])
            if i + 2 < len(lines):
                search_lines.append(lines[i + 2])
            
            search_text = ' '.join(search_lines)
            date_matches = re.findall(r'(\d{1,2}[/-]\d{1,2}[/-]\d{4})', search_text)
            for date_match in date_matches:
                if is_valid_date(date_match):
                    return date_match

    all_date_patterns = re.findall(r'(\d{1,2}[/-]\d{1,2}[/-]\d{4})', text)
    for date_candidate in all_date_patterns:
        if is_valid_date(date_candidate):
            idx = text.find(date_candidate)
            if idx != -1:
                if idx > 0 and text[idx-1].isdigit():
                    continue
                end_idx = idx + len(date_candidate)
                if end_idx < len(text) and text[end_idx].isdigit():
                    continue
                return date_candidate

    return ""

def extract_seller_info(text):
    """Extract seller information"""
    seller_name = ""
    seller_address = ""

    seller_match = re.search(r'Seller\s*:?\s*\n\s*([^\n]+)', text, re.IGNORECASE)
    if seller_match:
        seller_name = seller_match.group(1).strip()

        lines = text.split('\n')
        seller_idx = -1
        for i, line in enumerate(lines):
            if seller_name in line:
                seller_idx = i
                break

        if seller_idx >= 0 and seller_idx + 1 < len(lines):
            address_lines = []
            for i in range(seller_idx + 1, min(seller_idx + 4, len(lines))):
                line = lines[i].strip()
                if line and not line.lower().startswith('client') and not line.lower().startswith('tax'):
                    address_lines.append(line)
                else:
                    break
            seller_address = ', '.join(address_lines)

    return f"{seller_name}, {seller_address}".strip(', ')

def extract_client_info(text):
    """Extract client information"""
    client_name = ""
    client_address = ""

    client_match = re.search(r'Client\s*:?\s*\n\s*([^\n]+)', text, re.IGNORECASE)
    if client_match:
        client_name = client_match.group(1).strip()

        lines = text.split('\n')
        client_idx = -1
        for i, line in enumerate(lines):
            if client_name in line:
                client_idx = i
                break

        if client_idx >= 0 and client_idx + 1 < len(lines):
            address_lines = []
            for i in range(client_idx + 1, min(client_idx + 3, len(lines))):
                line = lines[i].strip()
                if line and not line.lower().startswith('tax') and not line.lower().startswith('items'):
                    address_lines.append(line)
                else:
                    break
            client_address = ', '.join(address_lines)

    return f"{client_name}, {client_address}".strip(', ')

def extract_summary_totals(text):
    """Extract VAT%, Net Worth, VAT, and Gross Worth from SUMMARY section"""
    vat_percent = ""
    net_worth = ""
    vat_amount = ""
    gross_worth = ""

    lines = text.split('\n')

    for i, line in enumerate(lines):
        if 'vat' in line.lower():
            percent_match_line = re.search(r'(\d+)\s*%', line)
            if percent_match_line:
                vat_percent = percent_match_line.group(1) + "%"
                break
            for j in range(i + 1, min(i + 4, len(lines))):
                percent_match_next = re.search(r'(\d+)\s*%', lines[j])
                if percent_match_next:
                    vat_percent = percent_match_next.group(1) + "%"
                    break
            if vat_percent:
                break

    for line in lines:
        if 'total' in line.lower():
            match = re.search(r'total.*?(?:\$?\s*([\d\s,]+\.?\d+))\s+(?:\$?\s*([\d\s,]+\.?\d+))\s+(?:\$?\s*([\d\s,]+\.?\d+))', line, re.IGNORECASE)
            if match:
                net_worth = "$" + match.group(1).replace(" ", "").strip()
                vat_amount = "$" + match.group(2).replace(" ", "").strip()
                gross_worth = "$" + match.group(3).replace(" ", "").strip()
                break

    if not (net_worth and vat_amount and gross_worth):
        text_lower = text.lower()

        net_match = re.search(r'(?:net\s*worth|amount\s*due)\s*[:\s]*\$?([\d\s,]+\.?\d+)', text_lower)
        if net_match:
            net_worth = "$" + net_match.group(1).replace(" ", "").strip()

        vat_amount_match = re.search(r'\bvat\b(?!\s*[%])\s*[:\s]*\$?([\d\s,]+\.?\d+)', text_lower)
        if vat_amount_match:
            vat_amount = "$" + vat_amount_match.group(1).replace(" ", "").strip()

        gross_match = re.search(r'(?:gross\s*worth|total\s*amount)\s*[:\s]*\$?([\d\s,]+\.?\d+)', text_lower)
        if gross_match:
            gross_worth = "$" + gross_match.group(1).replace(" ", "").strip()

    return vat_percent, net_worth, vat_amount, gross_worth

class InvoiceProcessor:
    """Model class to handle invoice processing and saving"""

    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=1000)
        self.processed_data = []
        self.model_version = "1.0"
        self.is_fitted = False

    def load_existing_model(self):
        """Load existing model if available"""
        if os.path.exists(MODEL_FILE):
            try:
                with open(MODEL_FILE, 'rb') as f:
                    model_data = pickle.load(f)
                self.vectorizer = model_data['vectorizer']
                self.processed_data = model_data['processed_data']
                self.model_version = model_data['model_version']
                self.is_fitted = model_data.get('is_fitted', False)
                return True
            except Exception as e:
                st.warning(f"Could not load existing model: {str(e)}")
                return False
        return False

    def fit(self, texts):
        """Fit the vectorizer on text data"""
        if texts:
            try:
                self.vectorizer.fit(texts)
                self.is_fitted = True
            except Exception as e:
                st.warning(f"Error fitting vectorizer: {str(e)}")

    def add_data(self, invoice_no, raw_text, image_name):
        """Add new data to the processor"""
        self.processed_data.append({
            'invoice_no': invoice_no,
            'raw_text': raw_text,
            'image_name': image_name,
            'timestamp': datetime.now()
        })

    def save_model(self, filename=MODEL_FILE):
        """Save the trained model"""
        model_data = {
            'vectorizer': self.vectorizer,
            'processed_data': self.processed_data,
            'model_version': self.model_version,
            'is_fitted': self.is_fitted,
            'timestamp': datetime.now()
        }

        with open(filename, 'wb') as f:
            pickle.dump(model_data, f)

        return filename

def process_invoice(image, image_name, processor=None):
    """Main function to process invoice and extract structured data"""
    
    original_image = load_and_preprocess_image(image)
    binary_image, contrast_enhanced, gray_image = enhance_image_quality(original_image)

    text_binary, _ = extract_text_from_image(binary_image)
    text_contrast, _ = extract_text_from_image(contrast_enhanced)
    text_gray, _ = extract_text_from_image(gray_image)

    texts = [text_binary, text_contrast, text_gray]
    final_text = max(texts, key=len)

    invoice_no = extract_invoice_number(final_text)
    date_of_issue = extract_date_of_issue(final_text)
    seller = extract_seller_info(final_text)
    client = extract_client_info(final_text)
    vat_percent, net_worth, vat_amount, gross_worth = extract_summary_totals(final_text)

    if processor:
        processor.add_data(invoice_no, final_text, image_name)

    return {
        'invoice_no': invoice_no,
        'date_of_issue': date_of_issue,
        'seller': seller,
        'client': client,
        'vat_percent': vat_percent,
        'net_worth': net_worth,
        'vat': vat_amount,
        'gross_worth': gross_worth,
        'raw_text': final_text,
        'processing_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'image_filename': image_name,
        'images': {
            'original': cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB),
            'gray': gray_image,
            'contrast': contrast_enhanced,
            'binary': binary_image
        }
    }

def append_to_master_excel(result):
    """Append new invoice data to the master Excel file"""
    record = {
        'Invoice No': result['invoice_no'],
        'Date of Issue': result['date_of_issue'],
        'Seller': result['seller'],
        'Client': result['client'],
        'VAT (%)': result['vat_percent'],
        'Net Worth': result['net_worth'],
        'VAT': result['vat'],
        'Gross Worth': result['gross_worth'],
        'Processing Date': result['processing_date'],
        'Image Filename': result['image_filename']
    }

    if os.path.exists(MASTER_EXCEL_FILE):
        try:
            existing_df = pd.read_excel(MASTER_EXCEL_FILE)
        except Exception as e:
            existing_df = pd.DataFrame()

        new_df = pd.DataFrame([record])
        updated_df = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        updated_df = pd.DataFrame([record])

    updated_df.to_excel(MASTER_EXCEL_FILE, index=False)

    return len(updated_df)

# Main Streamlit App
def main():
    st.title("📄 Invoice OCR Processing System")
    st.markdown("### Automated Invoice Data Extraction with Machine Learning")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # Model management
        st.subheader("Model Management")
        if os.path.exists(MODEL_FILE):
            st.success(f"✅ Model file found")
            if os.path.exists(MASTER_EXCEL_FILE):
                df = pd.read_excel(MASTER_EXCEL_FILE)
                st.info(f"📊 Database: {len(df)} invoices")
        else:
            st.warning("⚠️ No existing model found")
        
        st.markdown("---")
        
        # Upload existing files
        st.subheader("📤 Upload Existing Files")
        uploaded_model = st.file_uploader("Upload Model File (.pkl)", type=['pkl'], key="model_upload")
        uploaded_excel = st.file_uploader("Upload Database File (.xlsx)", type=['xlsx'], key="excel_upload")
        
        if uploaded_model:
            with open(MODEL_FILE, 'wb') as f:
                f.write(uploaded_model.getbuffer())
            st.success("Model file uploaded!")
        
        if uploaded_excel:
            with open(MASTER_EXCEL_FILE, 'wb') as f:
                f.write(uploaded_excel.getbuffer())
            st.success("Database file uploaded!")
        
        st.markdown("---")
        
        # Display options
        st.subheader("🖼️ Display Options")
        show_processed_images = st.checkbox("Show Processed Images", value=True)
        show_raw_text = st.checkbox("Show Extracted Raw Text", value=False)
    
    # Initialize processor
    if 'processor' not in st.session_state:
        st.session_state.processor = InvoiceProcessor()
        st.session_state.processor.load_existing_model()
    
    # Main content
    tab1, tab2, tab3 = st.tabs(["📤 Upload & Process", "📊 View Database", "📥 Download Files"])
    
    with tab1:
        st.header("Upload Invoice Images")
        
        uploaded_files = st.file_uploader(
            "Choose invoice image(s)",
            type=['png', 'jpg', 'jpeg', 'tiff', 'bmp'],
            accept_multiple_files=True,
            help="Upload one or more invoice images to process"
        )
        
        if uploaded_files:
            st.success(f"✅ {len(uploaded_files)} file(s) uploaded")
            
            if st.button("🚀 Process Invoices", type="primary"):
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                all_results = []
                
                for idx, uploaded_file in enumerate(uploaded_files):
                    status_text.text(f"Processing {uploaded_file.name}... ({idx+1}/{len(uploaded_files)})")
                    
                    try:
                        image = Image.open(uploaded_file)
                        
                        with st.spinner(f"Analyzing {uploaded_file.name}..."):
                            result = process_invoice(image, uploaded_file.name, st.session_state.processor)
                            all_results.append(result)
                            
                            total_invoices = append_to_master_excel(result)
                        
                        # Display results
                        st.markdown("---")
                        col1, col2 = st.columns([1, 2])
                        
                        with col1:
                            st.image(image, caption=uploaded_file.name, width='stretch')
                        
                        with col2:
                            st.subheader("📋 Extracted Information")
                            
                            info_col1, info_col2 = st.columns(2)
                            
                            with info_col1:
                                st.metric("Invoice No", result['invoice_no'] or "Not found")
                                st.metric("Date of Issue", result['date_of_issue'] or "Not found")
                                st.metric("VAT %", result['vat_percent'] or "Not found")
                                st.metric("Net Worth", result['net_worth'] or "Not found")
                            
                            with info_col2:
                                st.metric("VAT Amount", result['vat'] or "Not found")
                                st.metric("Gross Worth", result['gross_worth'] or "Not found")
                                st.write("**Seller:**", result['seller'] or "Not found")
                                st.write("**Client:**", result['client'] or "Not found")
                        
                        if show_processed_images:
                            st.subheader("🖼️ Image Processing Steps")
                            img_cols = st.columns(4)
                            
                            with img_cols[0]:
                                st.image(result['images']['original'], caption="Original", width='stretch')
                            with img_cols[1]:
                                st.image(result['images']['gray'], caption="Grayscale", width='stretch')
                            with img_cols[2]:
                                st.image(result['images']['contrast'], caption="Enhanced", width='stretch')
                            with img_cols[3]:
                                st.image(result['images']['binary'], caption="Binary", width='stretch')
                        
                        if show_raw_text:
                            with st.expander("📝 View Extracted Raw Text"):
                                st.text(result['raw_text'])
                        
                    except Exception as e:
                        st.error(f"❌ Error processing {uploaded_file.name}: {str(e)}")
                        continue
                    
                    progress_bar.progress((idx + 1) / len(uploaded_files))
                
                status_text.empty()
                progress_bar.empty()
                
                # Save model
                if all_results:
                    all_texts = [result['raw_text'] for result in all_results]
                    
                    if st.session_state.processor.processed_data:
                        existing_texts = [data['raw_text'] for data in st.session_state.processor.processed_data]
                        all_texts = existing_texts + all_texts
                    
                    st.session_state.processor.fit(all_texts)
                    st.session_state.processor.save_model()
                    
                    st.success(f"✅ Successfully processed {len(all_results)} invoice(s)!")
                    st.balloons()
    
    with tab2:
        st.header("📊 Invoice Database")
        
        if os.path.exists(MASTER_EXCEL_FILE):
            df = pd.read_excel(MASTER_EXCEL_FILE)
            
            st.subheader(f"Total Invoices: {len(df)}")
            
            # Search functionality
            search_term = st.text_input("🔍 Search invoices", placeholder="Search by invoice no, seller, client...")
            
            if search_term:
                mask = df.astype(str).apply(lambda row: row.str.contains(search_term, case=False).any(), axis=1)
                filtered_df = df[mask]
            else:
                filtered_df = df
            
            # Display dataframe
            st.dataframe(filtered_df, width='stretch', height=400)
            
            # Statistics
            st.subheader("📈 Statistics")
            stat_col1, stat_col2, stat_col3 = st.columns(3)
            
            with stat_col1:
                st.metric("Total Records", len(df))
            with stat_col2:
                unique_sellers = df['Seller'].nunique()
                st.metric("Unique Sellers", unique_sellers)
            with stat_col3:
                unique_clients = df['Client'].nunique()
                st.metric("Unique Clients", unique_clients)
            
        else:
            st.info("📭 No database file found. Process some invoices to create one!")
    
    with tab3:
        st.header("📥 Download Files")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if os.path.exists(MASTER_EXCEL_FILE):
                with open(MASTER_EXCEL_FILE, 'rb') as f:
                    st.download_button(
                        label="📊 Download Database (Excel)",
                        data=f,
                        file_name=MASTER_EXCEL_FILE,
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    )
            else:
                st.info("No database file available")
        
        with col2:
            if os.path.exists(MODEL_FILE):
                with open(MODEL_FILE, 'rb') as f:
                    st.download_button(
                        label="🤖 Download Model File",
                        data=f,
                        file_name=MODEL_FILE,
                        mime="application/octet-stream"
                    )
            else:
                st.info("No model file available")
        
        st.markdown("---")
        st.info("💡 **Tip:** Keep both files for future sessions. Upload them in the sidebar to continue with existing data!")

if __name__ == "__main__":
    main()
