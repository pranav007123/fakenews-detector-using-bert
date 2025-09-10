from fpdf import FPDF
from datetime import date

# SRS content (edit these variables as needed)
PROJECT_TITLE = "Fake News Detector"
VERSION = "1.0"
SUBMISSION_DATE = date.today().strftime('%Y-%m-%d')
PREPARED_BY = "[Your Name]"

SRS_CONTENT = [
    ("1. Introduction", [
        ("1.1. Purpose", "This SRS defines the requirements for the Fake News Detector software system. Its goal is to specify the functionalities, constraints, and interfaces for a system that classifies news articles as 'fake' or 'real' using machine learning."),
        ("1.2. Document Conventions", "Headings are numbered for clarity. Requirements are labeled as FR (Functional Requirement) or NFR (Non-Functional Requirement). 'Shall' indicates a mandatory requirement."),
        ("1.3. Intended Audience and Reading Suggestions", "Project Team: Focus on Sections 3 and 5 for implementation details. Faculty Advisor/Evaluators: Review Sections 1, 2, and 4 for project scope and analysis. Future Developers: Pay attention to Section 6 for enhancement ideas."),
        ("1.4. Project Scope", "The project will: Accept news articles as input. Classify them as 'fake' or 'real'. Provide a simple user interface for input and results. Be limited to English-language news. Not provide explanations for classifications (future work)."),
        ("1.5. Definitions, Acronyms, and Abbreviations", "BERT: Bidirectional Encoder Representations from Transformers. ML: Machine Learning. UI: User Interface. CSV: Comma-Separated Values.")
    ]),
    ("2. Overall Description", [
        ("2.1. Product Perspective", "This is a standalone product, but could be integrated into larger news aggregation or social media platforms."),
        ("2.2. Product Functions", "Load and preprocess news datasets. Train and save a BERT-based classification model. Accept user input (news text) and output prediction. Display results via a simple interface."),
        ("2.3. User Characteristics", "End Users: General public, journalists, students. Skill Level: Basic computer literacy; no ML expertise required."),
        ("2.4. Constraints", "Runs on Windows 10+. Requires Python 3.x and specified libraries (see requirements.txt). Limited to provided datasets for training."),
        ("2.5. Assumptions and Dependencies", "Assumes users have access to a compatible system. Depends on open-source ML libraries (e.g., transformers, scikit-learn).")
    ]),
    ("3. Specific Requirements", [
        ("3.1. Functional Requirements", "FR001: News Input - Accepts news article text from the user. FR002: News Classification - Classifies input as 'fake' or 'real'. FR003: Model Training (Admin/Developer) - Trains model on labeled dataset. FR004: Results Display - Shows prediction result to user."),
        ("3.2. Non-Functional Requirements", "NFR001: Performance - The system shall return predictions within 2 seconds for single news articles. NFR002: Security - User data shall not be stored after prediction. NFR003: Usability - The UI shall be simple and require no technical knowledge."),
        ("3.3. External Interface Requirements", "User Interfaces: Simple web or command-line interface for input and output. Hardware Interfaces: None. Software Interfaces: Uses Python libraries: transformers, scikit-learn, pandas, etc. Communications Interfaces: None."),
        ("3.4. Data Model/Database Requirements", "Data stored in CSV files. Model files saved in standard formats (e.g., .safetensors, .pkl).")
    ]),
    ("4. Problem Identification & Analysis", [
        ("4.1. Problem Statement", "[Write your own concise statement about the spread of fake news and the need for automated detection.]") ,
        ("4.2. Analysis of Existing Solutions/Literature Review", "[Summarize and critically analyze existing fake news detection systems, their strengths/weaknesses, and how your approach differs or improves.]") ,
        ("4.3. Proposed Approach and Innovation", "[Describe your use of BERT or other ML models, any novel preprocessing, or unique aspects of your solution.]") ,
        ("4.4. Research Questions (if applicable)", "[List any research questions your project aims to answer.]")
    ]),
    ("5. System Architecture (High-Level Design)", [
        ("Diagram", "[User] --> [UI] --> [Preprocessing] --> [ML Model] --> [Result Display]"),
        ("Components", "User Interface (input/output), Preprocessing module, ML Model (BERT-based), Results display")
    ]),
    ("6. Future Enhancements/Research Directions", [
        ("", "Add explainable AI features. Support for multiple languages. Integration with web browsers or social media. Real-time news stream analysis.")
    ]),
    ("7. References", [
        ("", "[List all books, articles, datasets, and libraries you referenced.]")
    ]),
    ("8. Appendix", [
        ("", "[Include sample data, detailed diagrams, or additional information.]")
    ]),
    ("9. AI-Assisted Content Disclosure", [
        ("", "This Software Requirements Specification document was primarily developed by the student, [Your Name/Student ID]. AI tools (e.g., ChatGPT-4) were utilized to assist with brainstorming initial concepts for user roles, non-functional requirements, and for proofreading grammatical errors. All core analysis, detailed requirements, and critical decision-making reflect the original work and understanding of the author.")
    ])
]

class PDF(FPDF):
    def header(self):
        self.set_font('Arial', 'B', 14)
        self.cell(0, 10, f'Software Requirements Specification (SRS)', ln=True, align='C')
        self.set_font('Arial', '', 12)
        self.cell(0, 10, f'Project Title: {PROJECT_TITLE}', ln=True, align='C')
        self.ln(5)
    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')

def add_section(pdf, title, content):
    pdf.set_font('Arial', 'B', 12)
    pdf.cell(0, 10, title, ln=True)
    pdf.set_font('Arial', '', 11)
    if isinstance(content, list):
        for sub in content:
            if isinstance(sub, tuple):
                sub_title, sub_content = sub
                if sub_title:
                    pdf.set_font('Arial', 'B', 11)
                    pdf.multi_cell(0, 8, sub_title)
                pdf.set_font('Arial', '', 11)
                pdf.multi_cell(0, 8, sub_content)
                pdf.ln(1)
            else:
                pdf.multi_cell(0, 8, str(sub))
                pdf.ln(1)
    else:
        pdf.multi_cell(0, 8, str(content))
    pdf.ln(2)

def main():
    pdf = PDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_title(f"SRS - {PROJECT_TITLE}")
    pdf.set_author(PREPARED_BY)
    pdf.set_font('Arial', '', 12)
    pdf.cell(0, 10, f'Version: {VERSION}', ln=True)
    pdf.cell(0, 10, f'Date: {SUBMISSION_DATE}', ln=True)
    pdf.cell(0, 10, f'Prepared By: {PREPARED_BY}', ln=True)
    pdf.ln(5)
    for section_title, section_content in SRS_CONTENT:
        add_section(pdf, section_title, section_content)
    pdf.output('SRS_FakeNewsDetector.pdf')
    print('SRS PDF generated as SRS_FakeNewsDetector.pdf')

if __name__ == "__main__":
    main() 