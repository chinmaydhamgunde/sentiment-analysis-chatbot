import torch
import gradio as gr
import pandas as pd
from src.sentiment_analyzer import SentimentAnalyzer
import matplotlib.pyplot as plt
import io
from PIL import Image

# Initialize analyzer
print("Loading sentiment analyzer for Gradio interface...")
analyzer = SentimentAnalyzer()
print("✓ Gradio app ready!")

def analyze_text(text):
    """Analyze single text input"""
    if not text or not text.strip():
        return "⚠️ Please enter some text to analyze!", None, None
    
    result = analyzer.analyze_single(text)
    
    # Format output
    label = result['label']
    score = result['score']
    emoji = "😊" if label == "POSITIVE" else "😞"
    
    output = f"""
    ## {emoji} Sentiment: {label}
    
    **Confidence Score:** {score:.2%}
    
    **Analysis:**
    - The text expresses a **{label.lower()}** sentiment
    - Model confidence: {score:.2%}
    - Timestamp: {result['timestamp']}
    """
    
    # Create confidence bar chart
    fig, ax = plt.subplots(figsize=(6, 2))
    ax.barh(['Confidence'], [score], color='green' if label == 'POSITIVE' else 'red')
    ax.set_xlim(0, 1)
    ax.set_xlabel('Confidence Score')
    ax.set_title(f'{label} Sentiment')
    plt.tight_layout()
    
    # Convert plot to image
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    buf.seek(0)
    img = Image.open(buf)
    plt.close()
    
    return output, img, result

def analyze_batch_text(texts):
    """Analyze multiple texts (one per line)"""
    if not texts or not texts.strip():
        return "⚠️ Please enter some texts to analyze (one per line)!", None, None
    
    # Split by newlines
    text_list = [t.strip() for t in texts.split('\n') if t.strip()]
    
    if len(text_list) == 0:
        return "⚠️ No valid texts found!", None, None
    
    # Analyze
    results = analyzer.analyze_batch(text_list)
    stats = analyzer.get_statistics(results)
    
    # Create DataFrame
    df = pd.DataFrame(results)
    
    # Format output
    output = f"""
    ## 📊 Batch Analysis Results
    
    **Total Analyzed:** {stats['total_analyzed']}
    
    **Sentiment Distribution:**
    - 😊 Positive: {stats['positive_count']} ({stats['positive_percentage']}%)
    - 😞 Negative: {stats['negative_count']} ({stats['negative_percentage']}%)
    
    **Average Confidence:** {stats['avg_confidence']:.2%}
    
    **High Confidence Predictions:** {stats['high_confidence_count']}
    """
    
    # Create pie chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Pie chart
    labels = ['Positive', 'Negative']
    sizes = [stats['positive_count'], stats['negative_count']]
    colors = ['#90EE90', '#FFB6C6']
    ax1.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
    ax1.set_title('Sentiment Distribution')
    
    # Confidence distribution
    confidences = df['score'].tolist()
    ax2.hist(confidences, bins=10, color='skyblue', edgecolor='black')
    ax2.set_xlabel('Confidence Score')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Confidence Score Distribution')
    
    plt.tight_layout()
    
    # Convert to image
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    buf.seek(0)
    img = Image.open(buf)
    plt.close()
    
    return output, img, df[['text', 'label', 'score']]

def analyze_csv(file):
    """Analyze CSV file with reviews"""
    if file is None:
        return "⚠️ Please upload a CSV file!", None, None
    
    try:
        # Read CSV
        df = pd.read_csv(file.name)
        
        # Find text column (look for common names)
        text_col = None
        for col in ['review', 'text', 'comment', 'feedback', 'message']:
            if col in df.columns:
                text_col = col
                break
        
        if text_col is None:
            text_col = df.columns[0]  # Use first column
        
        # Analyze
        df_analyzed = analyzer.analyze_dataframe(df, text_column=text_col)
        
        # Get statistics
        results = df_analyzed.to_dict('records')
        stats = analyzer.get_statistics(results)
        
        # Format output
        output = f"""
        ## 📁 CSV Analysis Results
        
        **File:** {file.name.split('/')[-1]}
        **Total Reviews:** {stats['total_analyzed']}
        
        **Sentiment Distribution:**
        - 😊 Positive: {stats['positive_count']} ({stats['positive_percentage']}%)
        - 😞 Negative: {stats['negative_count']} ({stats['negative_percentage']}%)
        
        **Average Confidence:** {stats['avg_confidence']:.2%}
        """
        
        # Create visualization
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Sentiment bar chart
        sentiments = ['Positive', 'Negative']
        counts = [stats['positive_count'], stats['negative_count']]
        colors = ['green', 'red']
        ax1.bar(sentiments, counts, color=colors, alpha=0.7)
        ax1.set_ylabel('Count')
        ax1.set_title('Sentiment Distribution')
        
        # Confidence by sentiment
        positive_conf = df_analyzed[df_analyzed['sentiment'] == 'POSITIVE']['confidence'].tolist()
        negative_conf = df_analyzed[df_analyzed['sentiment'] == 'NEGATIVE']['confidence'].tolist()
        
        ax2.boxplot([positive_conf, negative_conf], labels=['Positive', 'Negative'])
        ax2.set_ylabel('Confidence Score')
        ax2.set_title('Confidence by Sentiment')
        
        plt.tight_layout()
        
        # Convert to image
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        buf.seek(0)
        img = Image.open(buf)
        plt.close()
        
        return output, img, df_analyzed[[text_col, 'sentiment', 'confidence']]
        
    except Exception as e:
        return f"❌ Error processing file: {str(e)}", None, None

# Create Gradio interface with tabs
with gr.Blocks(title="Sentiment Analysis System") as demo:
    
    gr.Markdown("""
    # 🎭 Sentiment Analysis System
    ### Powered by DistilBERT Transformer Model
    
    Analyze the sentiment (positive/negative) of text using state-of-the-art AI.
    """)
    
    with gr.Tabs():
        # Tab 1: Single Text Analysis
        with gr.Tab("📝 Single Text"):
            with gr.Row():
                with gr.Column():
                    text_input = gr.Textbox(
                        label="Enter text to analyze",
                        placeholder="Type or paste your text here...",
                        lines=5
                    )
                    text_button = gr.Button("Analyze Sentiment", variant="primary")
                
                with gr.Column():
                    text_output = gr.Markdown(label="Analysis Result")
                    text_chart = gr.Image(label="Confidence Visualization")
            
            gr.Examples(
                examples=[
                    ["This product is absolutely amazing! Best purchase ever!"],
                    ["Very disappointed with the quality. Would not recommend."],
                    ["The service was okay, nothing special."],
                    ["Fantastic experience! Will definitely come back!"],
                    ["Worst customer support I've ever dealt with."]
                ],
                inputs=text_input
            )
        
        # Tab 2: Batch Text Analysis
        with gr.Tab("📋 Batch Text"):
            with gr.Row():
                with gr.Column():
                    batch_input = gr.Textbox(
                        label="Enter multiple texts (one per line)",
                        placeholder="Line 1: First review\nLine 2: Second review\nLine 3: Third review...",
                        lines=10
                    )
                    batch_button = gr.Button("Analyze Batch", variant="primary")
                
                with gr.Column():
                    batch_output = gr.Markdown(label="Batch Results")
                    batch_chart = gr.Image(label="Statistics")
            
            batch_table = gr.Dataframe(label="Detailed Results")
        
        # Tab 3: CSV Upload
        with gr.Tab("📁 CSV Upload"):
            with gr.Row():
                with gr.Column():
                    csv_input = gr.File(
                        label="Upload CSV file",
                        file_types=[".csv"]
                    )
                    gr.Markdown("""
                    **CSV Format:**
                    - Must contain a column with text/reviews
                    - Accepted column names: `review`, `text`, `comment`, `feedback`, `message`
                    - Or uses the first column by default
                    """)
                    csv_button = gr.Button("Analyze CSV", variant="primary")
                
                with gr.Column():
                    csv_output = gr.Markdown(label="CSV Analysis")
                    csv_chart = gr.Image(label="Visualizations")
            
            csv_table = gr.Dataframe(label="Results Table")
    
    # Event handlers
    text_button.click(
        fn=analyze_text,
        inputs=text_input,
        outputs=[text_output, text_chart, gr.JSON(visible=False)]
    )
    
    batch_button.click(
        fn=analyze_batch_text,
        inputs=batch_input,
        outputs=[batch_output, batch_chart, batch_table]
    )
    
    csv_button.click(
        fn=analyze_csv,
        inputs=csv_input,
        outputs=[csv_output, csv_chart, csv_table]
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=True)
