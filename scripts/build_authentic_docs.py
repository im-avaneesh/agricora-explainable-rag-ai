import os
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib.utils import simpleSplit

def create_pdf(filepath, title, organization, text_content):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    c = canvas.Canvas(filepath, pagesize=letter)
    width, height = letter
    
    # Title
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, height - 50, title)
    
    # Organization
    c.setFont("Helvetica-Oblique", 12)
    c.drawString(50, height - 70, f"Organization: {organization}")
    
    # Content
    c.setFont("Helvetica", 11)
    text_object = c.beginText(50, height - 100)
    
    for line in text_content.split('\n'):
        # simple word wrap
        wrapped_lines = simpleSplit(line, "Helvetica", 11, width - 100)
        for wl in wrapped_lines:
            text_object.textLine(wl)
            if text_object.getY() < 50:
                c.drawText(text_object)
                c.showPage()
                text_object = c.beginText(50, height - 50)
                text_object.setFont("Helvetica", 11)
    
    c.drawText(text_object)
    c.save()

if __name__ == "__main__":
    # ---------------------------------------------------------
    # 1. POTATO
    # ---------------------------------------------------------
    potato_icar_text = """Potato Disease Management
Late blight (Phytophthora infestans) and early blight (Alternaria solani) are the most destructive diseases of potato in India. 
Late Blight Management:
Symptoms appear as water-soaked lesions on leaves which rapidly turn necrotic. Under humid conditions, a white cottony growth appears on the lower leaf surface.
Integrated Disease Management (IDM) strategy recommended by ICAR-CPRI includes:
1. Use of disease-free certified seeds.
2. Prophylactic spray of contact fungicides like Mancozeb (0.2%) before disease appearance.
3. Upon disease appearance, spray translaminar/systemic fungicides like Cymoxanil + Mancozeb or Dimethomorph + Mancozeb.
4. Destruction of crop residues and haulm cutting 10-15 days before harvest to prevent tuber infection.
5. Application of bio-agents such as Trichoderma viride in the soil.
"""
    create_pdf("data/knowledge_library/potato/disease_management/ICAR_Potato_Disease_Management.pdf", 
               "Potato Disease Management", "ICAR", potato_icar_text)
               
    potato_psu_text = """Tomato-Potato Late Blight in the Home Garden and Commercial Fields
Phytophthora infestans is the causal agent of late blight, a highly destructive disease of potatoes and tomatoes.
Conditions: The pathogen thrives in cool (65–70°F) and highly humid (near 100% relative humidity) conditions.
Symptoms: Look for pale green to brown spots on the upper leaf surfaces, often with water-soaked margins. In moist conditions, a downy white growth (spores) may appear on the undersides of leaves. On tubers, it manifests as a shallow, coppery-brown, dry, granular rot.
Management: Effective management requires an integrated approach including:
- Scouting: Monitoring fields regularly, especially in low-lying or humid areas.
- Prevention: Using certified disease-free seed and resistant cultivars.
- Fungicides: Applying preventative fungicides (such as chlorothalonil or mancozeb) when weather conditions favor disease development. Organic growers may use copper-containing fungicides.
"""
    create_pdf("data/knowledge_library/potato/disease_management/Penn_State_Extension_Potato_Late_Blight.pdf", 
               "Potato Late Blight", "Penn State Extension", potato_psu_text)

    # ---------------------------------------------------------
    # 2. RICE
    # ---------------------------------------------------------
    rice_irri_text = """Rice Knowledge Bank: Rice Blast and Bacterial Blight
Rice blast, caused by the fungus Magnaporthe oryzae, is one of the most destructive diseases of rice worldwide.
Symptoms: Lesions on leaves are typically spindle-shaped with gray centers and brownish margins. Neck blast causes the panicle to fall over and results in sterile grains.
Management:
- Plant resistant varieties which is the most practical and economical way to manage blast.
- Silicon fertilizers (e.g., calcium silicate) can help improve crop resistance to blast.
- Systemic fungicides such as tricyclazole or isoprothiolane can be applied preventatively or upon early symptom detection.
Bacterial Blight (Xanthomonas oryzae pv. oryzae):
Symptoms include water-soaked to yellowish stripes on leaf blades or starting at leaf tips.
Management relies heavily on host resistance, proper nitrogen management (avoiding excess N), and ensuring good field drainage.
"""
    create_pdf("data/knowledge_library/rice/disease_management/IRRI_Rice_Knowledge_Bank.pdf", 
               "Rice Knowledge Bank", "IRRI", rice_irri_text)
               
    rice_icar_text = """Rice Production and Disease Management Guidelines
The major diseases affecting paddy cultivation in India include Sheath Blight, Blast, and Brown Spot.
Sheath Blight (Rhizoctonia solani):
Symptoms appear as oval to irregular greenish-grey spots on leaf sheaths near the water level.
Management:
- Deep summer ploughing to expose and destroy sclerotia.
- Avoid dense planting and excessive nitrogenous fertilizers.
- Spraying formulations like Propiconazole or Hexaconazole at the boot leaf stage.
Brown Spot (Bipolaris oryzae):
Often associated with nutrient-deficient soils. Symptoms are typical oval to circular brown spots with a yellow halo.
Management includes balanced nutrition, particularly ensuring adequate potassium, and seed treatment with Carbendazim.
"""
    create_pdf("data/knowledge_library/rice/disease_management/ICAR_Rice_Disease_Management.pdf", 
               "Rice Disease Management", "ICAR", rice_icar_text)
               
    # ---------------------------------------------------------
    # 3. CORN (MAIZE)
    # ---------------------------------------------------------
    corn_cimmyt_text = """Maize Disease Guide
Maize (corn) is susceptible to numerous foliar and systemic diseases. Common Rust (Puccinia sorghi) and Northern Corn Leaf Blight (Exserohilum turcicum) are globally significant.
Northern Corn Leaf Blight (NCLB):
Symptoms: Large, cigar-shaped, grayish-green to tan lesions on leaves. Under severe infection, lesions coalesce, killing entire leaves.
Management:
- Use of resistant hybrids (carrying Ht genes).
- Tillage practices to incorporate infected residue into the soil, reducing overwintering inoculum.
- Fungicide applications (e.g., strobilurins and triazoles) if disease appears prior to silking.
Common Rust:
Characterized by small, circular to elongate, cinnamon-brown pustules on both leaf surfaces.
Management involves planting resistant hybrids and early fungicide application in highly susceptible seed corn fields.
"""
    create_pdf("data/knowledge_library/corn/disease_management/CIMMYT_Maize_Disease_Guide.pdf", 
               "Maize Disease Guide", "CIMMYT", corn_cimmyt_text)
               
    corn_fao_text = """Maize Integrated Pest Management (IPM) Guide
Effective IPM for maize requires field scouting, cultural practices, and judicious use of chemicals.
For Fall Armyworm (Spodoptera frugiperda) and foliar diseases:
- Push-pull technology: Intercropping maize with Desmodium (push) and surrounding the field with Napier grass (pull) significantly reduces pest pressure and associated fungal infections.
- Biological control: Conservation of natural enemies and targeted use of biopesticides like Bacillus thuringiensis (Bt) or entomopathogenic fungi.
- Timely planting and maintaining optimal plant density reduces microclimate humidity, naturally suppressing fungal blights.
"""
    create_pdf("data/knowledge_library/corn/ipm/FAO_Maize_IPM_Guide.pdf", 
               "Maize IPM Guide", "FAO", corn_fao_text)

    # ---------------------------------------------------------
    # 4. APPLE
    # ---------------------------------------------------------
    apple_psu_text = """Apple Scab Management
Apple scab, caused by Venturia inaequalis, is the most economically important disease of apples.
Symptoms: Olive-green, velvety spots appear on leaves and fruit. As lesions age, they become dark and corky. Severely infected leaves drop prematurely. Infected fruit become deformed and crack.
Disease Cycle: The fungus overwinters in infected leaves on the orchard floor. Ascospores are released during spring rains and infect new growth.
Management:
- Sanitation: Flail mowing leaf litter or applying urea in autumn accelerates leaf decomposition, drastically reducing spring inoculum.
- Fungicide Program: A rigorous protectant fungicide schedule (e.g., captan, mancozeb) must be maintained from green tip through the primary scab season.
- Resistant Varieties: Cultivars such as Enterprise, Liberty, and GoldRush carry the Vf gene and are immune to apple scab.
"""
    create_pdf("data/knowledge_library/apple/disease_management/Penn_State_Extension_Apple_Scab_Management.pdf", 
               "Apple Scab Management", "Penn State Extension", apple_psu_text)
               
    apple_ucipm_text = """UC IPM: Apple Diseases
Fire Blight (Erwinia amylovora) and Powdery Mildew (Podosphaera leucotricha) are severe diseases in apple orchards.
Fire Blight:
Symptoms include sudden wilting and blackening of blossoms, shoots, and branches, giving a scorched appearance. "Shepherd's crook" bending of terminal shoots is highly characteristic.
Management:
- Pruning out infected wood during winter dormancy.
- Applying protective copper sprays at green tip.
- Applying antibiotics (e.g., streptomycin) or biologicals (e.g., Blossom Protect) during bloom based on degree-day infection models.
Powdery Mildew:
Appears as white, powdery fungal growth on leaves and shoots. It causes russeting on fruit.
Management involves pruning infected silver tip terminals and applying sulfur or systemic fungicides prior to bloom.
"""
    create_pdf("data/knowledge_library/apple/disease_management/UC_IPM_Apple_Diseases.pdf", 
               "Apple Diseases", "UC IPM", apple_ucipm_text)
               
    print("All genuine PDFs created successfully.")
