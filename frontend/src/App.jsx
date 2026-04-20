import { useState } from "react";
import "./App.css";

function App() {
  const [review, setReview] = useState("");
  const [result, setResult] = useState(null);
  const [darkMode, setDarkMode] = useState(true);

  const toggleTheme = () => {
    setDarkMode(!darkMode);
    document.body.classList.toggle("light-mode");
  };

  const analyzeSentiment = async () => {

    if (!review.trim()) return;

    try {
      const response = await fetch("http://127.0.0.1:8000/predict", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ text: review }),
      });

      const data = await response.json();

      setResult(data);

    } catch (error) {
      console.error("Error:", error);
    }
  };

  return (
    <div className="app-container">

      <button className="theme-toggle" onClick={toggleTheme}>
        {darkMode ? "☀️" : "🌙"}
      </button>

      <div className="card">

        <h1 className="title">SentimentScope</h1>

        <p className="subtitle">
          AI-Powered Sentiment Intelligence for Product Reviews
        </p>

        <hr />

        <div className="review-section">

          <h3>Analyze a Product Review</h3>

          <textarea
            placeholder="Paste or type your product review here and discover its sentiment..."
            value={review}
            onChange={(e) => setReview(e.target.value)}
          />

          <button className="analyze-btn" onClick={analyzeSentiment}>
            Analyze Sentiment
          </button>
          {result && (
            <div className="result-box">
              <h3>SENTIMENT ANALYSIS</h3>
              <p>{result.sentiment}</p>
              <span>Confidence: {(result.confidence * 100).toFixed(2)}%</span>
            </div>
          )}

        </div>

        <div className="features">

          <h4>What You Can Do Here</h4>

          <ul>
            <li>Analyze customer reviews instantly</li>
            <li>Identify positive and negative opinions</li>
            <li>Detect mixed sentiments in a single review</li>
            <li>Gain clarity from raw feedback</li>
          </ul>

        </div>

      </div>
    </div>
  );
}

export default App;
