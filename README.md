<p align="center"><img src="assets/banner.png" alt="HEBA, the blood donation assistant that shows its sources, or stays silent"></p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-9E1B32?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Gemini_API-9E1B32" alt="Gemini API">
  <img src="https://img.shields.io/badge/Gradio-6.33.1-9E1B32" alt="Gradio 6.33.1">
  <img src="https://img.shields.io/badge/Google_Colab-9E1B32?logo=googlecolab&logoColor=white" alt="Google Colab">
  <img src="https://img.shields.io/badge/Arabic_%2B_English-9E1B32" alt="Arabic and English">
</p>

<p align="center">
  <a href="https://heba-blood-donation.onrender.com"><img src="https://img.shields.io/badge/%E2%96%B6%20Live%20Demo-Open%20HEBA-0b7257?style=for-the-badge" alt="Live Demo: open HEBA" height="40"></a>
</p>

<p align="center">
  ⏳ <b>First visit?</b> The demo may take about a minute to wake up. Please keep the page open.
</p>

<p align="center" dir="rtl">
  ⏳ <b>أول مرة تفتح الرابط؟</b> قد يستغرق حوالي دقيقة، لا تغلق الصفحة.
</p>

<p align="center">
  📊 <a href="HEBA_Presentation.pptx"><b>Project presentation</b></a> (5 slides, PowerPoint)
</p>

You got a tattoo last month. Can you donate blood?

A chatbot can sound confident and still be wrong. **HEBA gives you the answer, the source, and proof that the two match.** If it can't find proof, it tells you so.

HEBA is an AI assistant for smart blood donation, built as a project for the LLM Engineering program at SDAIA Academy.

## 💬 See it in action

<p align="center"><img src="assets/chat.png" alt="Three HEBA chats: a Saudi dialect question and an English question answered with sources, and an off-topic question declined"></p>

The first two questions have answers in the sources, so HEBA cites them. A pizza recipe isn't in there, so HEBA declines instead of guessing. <sub>The images show real answers from the live demo.</sub>

**Try asking:**

| | Question | What happens |
|---|---|---|
| 🩸 | سويت وشم قبل شهر، متى أتبرع؟ | Understands Saudi dialect |
| 🌍 | What is the required level for hemoglobin? | Replies in English from Arabic sources |
| 🧬 | <span dir="rtl">فصيلتي &lrm;O+&lrm; أقدر أتبرع لمين؟</span> | Checks red cell compatibility |
| 🍕 | Write me a pizza recipe | Politely declines |

## 🔍 Look inside its head

<p align="center"><img src="assets/inspector.png" alt="The RAG Inspector shows the path from question to decision"></p>

The **RAG Inspector** follows every question from start to finish: what the search found, which engine found it, which checks passed, and what the question cost.

## 🧠 How it works

```mermaid
flowchart LR
    Q([Question]) --> N[Clean the text]
    N --> B[BM25<br/>matches words]
    N --> V[Vectors<br/>match meaning]
    B --> R[RRF merge]
    V --> R
    R --> G[Gemini writes<br/>answer + quote]
    G --> C{6 checks}
    C -->|all pass| A([Answer + source])
    C -->|any fail| X([Decline])
    style A fill:#0b7257,color:#fff,stroke:#0b7257
    style X fill:#b45309,color:#fff,stroke:#b45309
    style C fill:#9e1b32,color:#fff,stroke:#9e1b32
```

Gemini never gets the last word. Before you see an answer, the code asks:

1. Does it cite a reference?
2. Does that reference exist?
3. Was that passage really given to the model?
4. Is the passage still in force?
5. Is the quote in the passage, word for word?
6. Does every number come from the cited passage or the question?

One "no" and the answer is blocked.

## 📊 Does it work?

| Test | Result |
|---|---|
| Live questions with Gemini, Arabic and English | **21 of 21** as expected |
| Right passage in the top 4 results | **96%** of 23 questions |
| Wrong answers in backup mode | **0** of 29 questions |
| Time for a new answer | about **1 to 6 seconds** |
| Tokens | about **690** per question |
| Estimated cost | about **$0.0005** per question |

These are small, hand-written tests and some were used for tuning, so treat them as a promising start, not final proof.

<p align="center"><img src="assets/usage.png" alt="Each question uses about 690 tokens and costs an estimated $0.000465. Input is 7,448 of 8,971 tokens, while output makes up most of the cost"></p>

<details>
<summary><b>Full retrieval results</b></summary>

| Search | Hit@1 | Hit@4 | MRR |
|---|---|---|---|
| BM25 | 0.87 | 0.96 | 0.91 |
| Vector | 0.83 | 0.96 | 0.89 |
| **Hybrid** | **0.87** | **0.96** | **0.92** |

English questions use a separate list of English keywords for BM25, because the passages are in Arabic. On 24 English questions, BM25 alone put the right passage first in 23 and in the top 4 in all 24. The same author wrote the keywords and the questions, so expect lower scores on new wording. The table above covers Arabic questions only.

In backup mode, HEBA handled 22 of 29 questions correctly and declined 7 that it could have answered. Live tests ran on 16 December 2026. Cost uses paid-tier prices checked on the same day.

</details>

<details>
<summary><b>Token usage and cost</b></summary>

Measured on the live demo over 13 Gemini requests with Gemini 3.5 Flash-Lite:

| | Total | Average per request |
|---|---|---|
| Input tokens | 7,448 | 573 |
| Output tokens | 1,523 | 117 |
| Thinking tokens | 0 | 0 |
| **All tokens** | **8,971** | **690** |
| **Estimated cost** | **$0.006042** | **$0.000465** |

Prices used: $0.30 per million input tokens and $2.50 per million output tokens. Embedding calls for the search step are not included. The demo runs on the free tier, so these are estimates of the paid price, not charges.

</details>

## 🚀 Run it in 5 minutes

1. Open `HEBA_Live_Demo.ipynb` in [Google Colab](https://colab.research.google.com).
2. Get a Gemini API key from [Google AI Studio](https://aistudio.google.com).
3. In Colab, open 🔑 **Secrets**, add the key as `GEMINI_API_KEY`, and turn on **Notebook access**.
4. Choose **Runtime > Run all**.
5. Open the `gradio.live` link under the last cell and ask away.

No key? It still runs in backup mode and shows the matching source passage.

> 🔐 Never commit your API key. Anyone with your demo link uses your quota, and the link changes on every run.

<details>
<summary><b>Run it locally</b></summary>

Set the key, then start Jupyter or VS Code and run all cells.

```bash
export GEMINI_API_KEY="your-key"        # macOS or Linux
$env:GEMINI_API_KEY="your-key"          # Windows PowerShell
```

</details>

<details>
<summary><b>Settings you can change</b></summary>

| Setting | Default | What it does |
|---|---|---|
| `MODELS` | Gemini 3.5 Flash-Lite, then 3.8 Flash | Main model, then backup |
| `EMBED_MODEL` | `intfloat/multilingual-e5-small` | Turns text into vectors |
| `TOP_K` | 4 | Passages sent to Gemini |
| `RRF_K` | 60 | Balance used when merging rankings |
| `MIN_COVERAGE` | 0.55 | How strict backup mode is |

</details>

<details>
<summary><b>Host it on Render</b></summary>

`app.py` is the hosted version. It is ready for Render's free plan.

1. In [Render](https://render.com), choose **New > Blueprint** and select this repository.
2. Paste your key in `GEMINI_API_KEY` when asked, then deploy.

To fit in a small server, this version uses Gemini embeddings instead of the local `multilingual-e5-small` model, so the retrieval results above apply to the notebook only. It also limits live questions to 40 per hour and 200 per day. Beyond that, HEBA answers from the source text.

</details>

## 📁 Files

| File | Purpose |
|---|---|
| `HEBA_Live_Demo.ipynb` | Full notebook with explanations and tests |
| `app.py` | Hosted version of the same assistant |
| `requirements.txt`, `render.yaml` | Hosting setup |
| `assets/` | Images used on this page |

## 📚 Where the answers come from

32 short Arabic passages, summarized from:

- [Saudi Ministry of Health: blood donation awareness](https://www.moh.gov.sa/awarenessplateform/VariousTopics/Pages/BloodDonation.aspx)
- [Saudi Ministry of Health: blood donation](https://www.moh.gov.sa/HealthAwareness/EducationalContent/PublicHealth/Pages/017.aspx)
- [Saudi Ministry of Health: donating in Ramadan](https://www.moh.gov.sa/awarenessplateform/SeasonalAndFestivalHealth/Educational-Content/Pages/Blood-donation.aspx)
- [American Society of Hematology: blood matching](https://www.hematology.org/Resources/Patients/Blood-Basics/Blood-Banking-and-Donation/Blood-Safety-and-Matching)
- [Al-Watan newspaper, citing the Ministry of Health](https://www.alwatan.com.sa/ampArticle/1169125), for where to donate

## ⚠️ Know its limits

- **HEBA informs, the blood bank decides.** In an emergency in Saudi Arabia, call 997.
- The checks catch invented quotes and numbers, but not every misreading.
- Official sources can differ, for example on hemoglobin limits.
- Compatibility answers cover red blood cells only, not plasma.
- It isn't connected to real blood banks or live requests yet.
- Don't enter real personal or health information.

---

<p align="center">
  Made with 🩸 by <b>Renad AlAli</b><br>
  Built for the LLM Engineering program at <a href="https://github.com/SDAIAAcademy">SDAIA Academy</a>.<br>
  Instructor: <b>Latifa Al-Abdulmuhsin</b>
</p>

<p align="center"><sub>© 2026 Renad AlAli. All rights reserved.</sub></p>
