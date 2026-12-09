# Dataset Details

**Source:** PlantVillage dataset from Kaggle (write the exact dataset name and link here).
**Classes used:** 13 (3 potato and 10 tomato). Other crops were removed to keep training fast.
**Split:** train from the original train folder. The original val folder was split in half into val and test.

| Class | Train | Val | Test |
|---|---|---|---|
| Potato___Early_blight | 800 | 100 | 100 |
| Potato___Late_blight | 800 | 100 | 100 |
| Potato___healthy | 121 | 15 | 16 |
| Tomato___Bacterial_spot | 1702 | 212 | 213 |
| Tomato___Early_blight | 800 | 100 | 100 |
| Tomato___Late_blight | 1527 | 191 | 191 |
| Tomato___Leaf_Mold | 761 | 95 | 96 |
| Tomato___Septoria_leaf_spot | 1417 | 177 | 177 |
| Tomato___Spider_mites Two-spotted_spider_mite | 1341 | 167 | 168 |
| Tomato___Target_Spot | 1123 | 140 | 141 |
| Tomato___Tomato_Yellow_Leaf_Curl_Virus | 4286 | 535 | 536 |
| Tomato___Tomato_mosaic_virus | 299 | 37 | 37 |
| Tomato___healthy | 1273 | 159 | 159 |
| **TOTAL** | **16250** | **2028** | **2034** |

**Known problem:** the classes are uneven. Potato___healthy has only 121 training images, so the model may be weaker on it. We will add our own phone photos to balance it.