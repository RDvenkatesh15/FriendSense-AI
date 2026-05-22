# Streamlit Community Cloud Deployment Guide

This project is fully prepared for FREE deployment on Streamlit Community Cloud.

## Prerequisites
1. A GitHub account.
2. A Streamlit Community Cloud account (sign up using your GitHub account at [share.streamlit.io](https://share.streamlit.io/)).

## Steps to Deploy

### 1. Push to GitHub
First, you need to push this project repository to GitHub:
1. Create a new repository on your GitHub account.
2. Initialize git in this directory (if not already initialized):
   ```bash
   git init
   git add .
   git commit -m "Initial commit for Streamlit Cloud deployment"
   ```
3. Link the local repository to your GitHub repository and push:
   ```bash
   git branch -M main
   git remote add origin https://github.com/yourusername/your-repo-name.git
   git push -u origin main
   ```
*(Note: Ensure your `dataset` and `models` folders are pushed, as Streamlit Community Cloud will need these files to run the app).*

### 2. Deploy on Streamlit Community Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io/) and log in.
2. Click on **New app**.
3. Select **Use existing repo** (or simply authorize GitHub if prompted).
4. Fill in the deployment form:
   - **Repository:** `yourusername/your-repo-name`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **App URL:** Customize the URL if you wish.
5. Click **Deploy!**

### 3. Wait for Build and Run
- Streamlit Cloud will automatically read `requirements.txt` and install all necessary dependencies.
- It will boot up your application and provide you with a live URL where your app is hosted.
- If you encounter any issues, click on "Manage app" in the bottom right corner of your deployed app to view the application logs.

## Important Notes
- **Relative Paths:** The application uses relative paths, ensuring it can locate the `models` and `dataset` folders correctly within the Linux-based Streamlit environment.
- **Requirements:** All required libraries (`streamlit`, `pandas`, `scikit-learn`, `plotly`, etc.) are listed in `requirements.txt`.
- **Resources:** Streamlit Community Cloud provides 1GB of RAM for free apps. Make sure your datasets and models stay within these limits.
