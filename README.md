# DataLyst – AI-Powered Business Insights & Forecasting App

DataLyst is a **Streamlit-based AI data analysis platform** that empowers businesses, startups, and local shops to make **data-driven decisions**.  
It combines **visualizations, predictions, forecasting, AI insights, and inventory management** into a single interactive dashboard.  

---

## 🚀 Features

- **📊 Charts & Visualizations**  
  Generate histograms, bar charts, pie/donut charts, scatter plots, box plots, and correlation heatmaps using Plotly.

- **🔮 Prediction Models**  
  Run **Linear Regression** and **Random Forest** models to compare accuracy (RMSE, R², MAE).  
  Download prediction results in CSV format.

- **📄 Cleaned Data View**  
  Automatically cleans missing values and allows you to view and analyze processed data.

- **📏 Statistics Dashboard**  
  Provides descriptive statistics including Mean, Median, Mode, Variance, Std Dev, IQR, Skewness, and Kurtosis.

- **💡 AI Insights (via OpenAI API)**  
  Ask business-related questions or generate **actionable recommendations** from dataset, visualizations, and prediction results.

- **📈 Forecasting**  
  - Supports **Prophet** (if installed) for time-series forecasting.  
  - Falls back to a **linear regression trend** when Prophet is unavailable.  

- **🛒 Inventory & GST Calculator**  
  Simple calculator to compute **Revenue, Profit, GST, and Total Price** for business items.

---

## 🛠️ Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/yourusername/datalyst.git
cd datalyst
python -m venv my_env
pip install -r requirements.txt
```

---

## ▶️ Usage

Run the app with:

```bash
streamlit run app.py
```

Then open your browser at `http://localhost:8501`.

---

## 🔑 OpenAI API Setup

To enable **AI Insights**:  

1. Create a file named `config.json` in the project root.  
2. Add your OpenAI API key:  

```json
{
  "OPENAI_API_KEY": "your_api_key_here",
  "MODEL_NAME": "gpt-4o-mini"
}
```

> Without a valid API key, the AI Insights tab will not generate recommendations.

---

## 📂 Project Structure

```
datalyst/
│── app.py             # Main Streamlit app
│── config.json        # OpenAI API key configuration (user-provided)
│── requirements.txt   # Python dependencies
│── README.md          # Project documentation
```

---

## 📊 Example Workflow

1. Upload a CSV/Excel dataset.  
2. Explore interactive charts and statistics.  
3. Train predictive models and compare results.  
4. Generate AI insights for business decisions.  
5. Forecast future trends using Prophet/linear regression.  
6. Manage inventory and calculate GST.  

---

## 🌟 Future Enhancements

- Better UI/UX improvements.  
- Support for more chart types.  
- Integration of additional prediction models.  
- Advanced forecasting with detailed reports.  
- Multi-item inventory management.  
- Automated report generation for decision-making.  

---

## 📜 License

This project is open-source under the **MIT License**.  
