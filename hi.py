import matplotlib.pyplot as plt

# Data for the graph
categories = ['Accuracy', 'Precision', 'Recall', 'Summarization', 'Scalability']
keyword_scores = [67.5, 2, 2, 0, 3]  # Rough numerical equivalents
proposed_scores = [87.5, 5, 5, 4, 5]

x = range(len(categories))

# Plotting the bar chart
plt.figure(figsize=(10, 6))
bar_width = 0.35
plt.bar(x, keyword_scores, width=bar_width, label='Keyword-Based', align='center')
plt.bar([i + bar_width for i in x], proposed_scores, width=bar_width, label='Proposed Semantic Analyzer', align='center')

plt.xlabel('Aspect')
plt.ylabel('Score (Normalized)')
plt.title('Keyword vs. Proposed Semantic Analyzer')
plt.xticks([i + bar_width / 2 for i in x], categories)
plt.legend()
plt.tight_layout()

# Save as PNG
output_path = "/mnt/data/semantic_comparison_chart.png"
plt.savefig(output_path)
plt.close()

output_path
