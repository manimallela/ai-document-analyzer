AI Document Analyzer 

## 📖 Description

This is a web application built with Python and Streamlit that analyzes uploaded documents using a Google AI model. It can extract key information, summarize text, or answer questions about the document's content.

## ⚙️ Installation and Setup

Follow these steps to get the application running on your local machine.

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/your-username/your-repository-name.git](https://github.com/your-username/your-repository-name.git)
    cd your-repository-name
    ```

2.  **Create and activate a virtual environment:**
    ```bash
    # For Windows
    python -m venv venv
    .\venv\Scripts\activate
    ```

3.  **Install the required packages:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Set up your API Key:**
    This application requires a Google API key. Create a file at `.streamlit/secrets.toml` and add your key like this:
    ```toml
    GOOGLE_API_KEY = "Your-Secret-API-Key-Goes-Here"
    ```

## ▶️ How to Run the Application

Once everything is set up, run the following command in your terminal:

```bash
streamlit run app.py
```

Open your web browser and navigate to `http://localhost:8501`.