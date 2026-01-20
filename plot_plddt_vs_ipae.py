import pandas as pd

# Load the uploaded file
file_path = '/mnt/data/pd5_provideSeq_Hotspot_styled_table.xlsx'
pd = 5

# Load the first sheet of the Excel file
data = pd.read_excel(file_path)
# Rename '77.84' to 'average pLDDT' in the new dataset as well
data = data.rename(columns={77.84: 'average pLDDT'})

# Filter data for points where y > 75 and x < 10 in the new dataset
highlighted_points = data[(data['average pLDDT'] > 75) & (data['iPAE'] < 10)]

# Create the plot again with "pd=1" added to the title
plt.figure(figsize=(8, 6))
plt.plot(data['iPAE'], data['average pLDDT'], 'o', markersize=5)

# Highlight the specific points
plt.plot(highlighted_points['iPAE'], highlighted_points['average pLDDT'], 'ro', markersize=7)

# Annotating the highlighted points with their 'Model'
for idx, row in highlighted_points.iterrows():
    plt.annotate(row['Model'], (row['iPAE'], row['average pLDDT']), textcoords="offset points", xytext=(5,5), ha='center')

# Adding the horizontal line for y = 75
plt.axhline(y=75, color='blue', linestyle='--')

# Adding the vertical line for x = 10
plt.axvline(x=10, color='green', linestyle='--')

# Adding labels and title
plt.xlabel('iPAE')
plt.ylabel('average pLDDT')

# Show specific tick at y=75
plt.yticks(list(plt.yticks()[0]) + [75])

# Title with "pd=1"
plt.title('2D Plot of iPAE vs average pLDDT (pd={0:2.0f})'.format(pd))

# Display the plot
plt.grid(True)
plt.tight_layout()
plt.show()
