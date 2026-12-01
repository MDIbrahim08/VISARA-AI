# ============================================================
# Visara - Sample Technical Document Generator
# Creates a multi-page engineering PDF with schematics, diagrams,
# and charts for live demonstration and testing.
# ============================================================

import os
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, Table, TableStyle, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from PIL import Image, ImageDraw, ImageFont

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "sample_docs")
os.makedirs(OUTPUT_DIR, exist_ok=True)
IMG_DIR = os.path.join(OUTPUT_DIR, "assets")
os.makedirs(IMG_DIR, exist_ok=True)


def create_diagram_cooling_system():
    """Generates Figure 1: Liquid Rocket Engine Cooling System Diagram."""
    img = Image.new("RGB", (700, 360), color="#0f172a")
    d = ImageDraw.Draw(img)

    # Title
    d.text((20, 15), "FIGURE 1: CLOSED-LOOP CRYOGENIC COOLING SCHEMATIC", fill="#38bdf8")

    # Main Combustion Chamber (Rocket Bell shape)
    d.polygon([(180, 80), (320, 80), (360, 260), (140, 260)], outline="#ef4444", width=3, fill="#1e293b")
    d.text((200, 160), "Combustion Chamber", fill="#f87171")
    d.text((215, 180), "Core Temp: 3200 K", fill="#cbd5e1")

    # Cooling Jacket Loop (Cyan Pipes)
    d.line([(120, 70), (120, 270), (380, 270), (380, 70), (120, 70)], fill="#00e5ff", width=4)
    d.text((130, 280), "Regenerative Cooling Jacket [Liquid Methane]", fill="#00e5ff")

    # Turbo-pump Unit
    d.rectangle([(440, 120), (580, 220)], outline="#22c55e", width=3, fill="#1e293b")
    d.text((455, 150), "Cryo-Turbopump", fill="#4ade80")
    d.text((465, 175), "Flow: 45 kg/s", fill="#cbd5e1")
    d.text((465, 195), "Pressure: 120 bar", fill="#cbd5e1")

    # Piping connecting pump to chamber
    d.line([(440, 170), (380, 170)], fill="#38bdf8", width=4)
    d.text((390, 150), "120 Bar Feed", fill="#38bdf8")

    # Pressure Relief Valve
    d.ellipse([(480, 50), (540, 100)], outline="#f59e0b", width=3, fill="#1e293b")
    d.line([(510, 100), (510, 120)], fill="#f59e0b", width=3)
    d.text((460, 30), "PRV-04 Relief Valve", fill="#fbbf24")
    d.text((465, 70), "Set: 140 bar", fill="#fbbf24")

    path = os.path.join(IMG_DIR, "fig1_cooling_system.png")
    img.save(path)
    return path


def create_diagram_circuit_schematic():
    """Generates Figure 2: Avionics Power Management Circuit Schematic."""
    img = Image.new("RGB", (700, 360), color="#090d16")
    d = ImageDraw.Draw(img)

    # Title
    d.text((20, 15), "FIGURE 2: AVIONICS POWER DISTRIBUTION & TELEMETRY CIRCUIT", fill="#a855f7")

    # Main Power Bus (28V DC)
    d.line([(50, 90), (650, 90)], fill="#eab308", width=3)
    d.text((60, 68), "+28V Flight Bus (Primary)", fill="#facc15")

    # Step-down Buck Converter IC
    d.rectangle([(180, 140), (320, 240)], outline="#38bdf8", width=3, fill="#1e293b")
    d.text((195, 170), "Buck Regulator U1", fill="#38bdf8")
    d.text((205, 195), "LM5145 (28V -> 5V)", fill="#cbd5e1")

    # Input line to U1
    d.line([(250, 90), (250, 140)], fill="#eab308", width=2)

    # Output 5V Line
    d.line([(320, 190), (420, 190)], fill="#22c55e", width=3)
    d.text((335, 170), "+5.0V Logic", fill="#4ade80")

    # Microcontroller (MCU)
    d.rectangle([(420, 130), (580, 260)], outline="#00e5ff", width=3, fill="#1e293b")
    d.text((435, 160), "Flight MCU (STM32H7)", fill="#00e5ff")
    d.text((445, 185), "Pin 12: SPI_MOSI", fill="#94a3b8")
    d.text((445, 205), "Pin 14: SPI_MISO", fill="#94a3b8")
    d.text((445, 225), "Pin 18: I2C_SDA (Temp)", fill="#94a3b8")

    # Ground Plane
    d.line([(50, 310), (650, 310)], fill="#64748b", width=3)
    d.text((60, 320), "Chassis Ground (GND_FLIGHT)", fill="#94a3b8")

    # Decoupling Capacitors
    d.rectangle([(120, 170), (140, 220)], outline="#ec4899", fill="#1e293b")
    d.line([(130, 90), (130, 170)], fill="#eab308", width=2)
    d.line([(130, 220), (130, 310)], fill="#64748b", width=2)
    d.text((80, 230), "C1 (10uF 50V)", fill="#f472b6")

    path = os.path.join(IMG_DIR, "fig2_circuit_schematic.png")
    img.save(path)
    return path


def create_chart_telemetry():
    """Generates Figure 3: Pressure vs Mass Flow Rate Operating Envelope."""
    img = Image.new("RGB", (700, 340), color="#0f172a")
    d = ImageDraw.Draw(img)

    d.text((20, 15), "FIGURE 3: TURBOPUMP OPERATING ENVELOPE (PRESSURE vs FLOW RATE)", fill="#22c55e")

    # Axes
    ox, oy = 100, 280
    d.line([(ox, oy), (620, oy)], fill="#64748b", width=2) # X axis
    d.line([(ox, oy), (ox, 60)], fill="#64748b", width=2)   # Y axis

    d.text((300, 305), "Mass Flow Rate (kg/s) ->", fill="#94a3b8")
    d.text((15, 140), "Pressure\n(Bar) ^", fill="#94a3b8")

    # Grid lines & ticks
    for i in range(1, 6):
        x = ox + i * 100
        d.line([(x, oy - 5), (x, oy + 5)], fill="#64748b", width=1)
        d.text((x - 10, oy + 10), f"{i * 10}", fill="#94a3b8")

    for i in range(1, 5):
        y = oy - i * 50
        d.line([(ox - 5, y), (ox + 5, y)], fill="#64748b", width=1)
        d.text((ox - 35, y - 5), f"{i * 35}", fill="#94a3b8")

    # Safe operating zone (Green polygon)
    d.polygon([(ox + 80, oy - 60), (ox + 420, oy - 190), (ox + 440, oy - 120), (ox + 120, oy - 40)], outline="#22c55e", width=2, fill="#064e3b")
    d.text((260, 170), "NOMINAL SAFE ZONE", fill="#4ade80")

    # Critical surge limit line (Red dashed line)
    d.line([(ox + 50, oy - 100), (ox + 450, oy - 230)], fill="#ef4444", width=3)
    d.text((380, 75), "CRITICAL CAVITATION LIMIT (Red)", fill="#f87171")

    # Operating Point marker (Cyan star/circle)
    cx, cy = ox + 320, oy - 150
    d.ellipse([(cx - 8, cy - 8), (cx + 8, cy + 8)], fill="#00e5ff", outline="#ffffff", width=2)
    d.text((cx + 12, cy - 12), "Nominal Operating Point [35 kg/s, 115 bar]", fill="#00e5ff")

    path = os.path.join(IMG_DIR, "fig3_telemetry_chart.png")
    img.save(path)
    return path


def build_pdf():
    """Compiles diagrams into a professional 3-page engineering technical report."""
    pdf_path = os.path.join(OUTPUT_DIR, "AeroSpace_Propulsion_Technical_Manual.pdf")
    doc = SimpleDocTemplate(pdf_path, pagesize=letter, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontSize=20,
        leading=24,
        textColor=colors.HexColor('#0f172a'),
        spaceAfter=10
    )
    h2_style = ParagraphStyle(
        'H2',
        parent=styles['Heading2'],
        fontSize=14,
        leading=18,
        textColor=colors.HexColor('#1e40af'),
        spaceBefore=12,
        spaceAfter=8
    )
    body_style = ParagraphStyle(
        'Body',
        parent=styles['Normal'],
        fontSize=10,
        leading=14,
        textColor=colors.HexColor('#334155'),
        spaceAfter=10
    )

    story = []

    # ── PAGE 1: Cryogenic Cooling Loop ───────────────────────────────────────
    story.append(Paragraph("AeroSpace Propulsion Technical Specification: Block-III", title_style))
    story.append(Paragraph("<b>Document Reference:</b> ENG-PROP-2026-V3 | <b>Classification:</b> Controlled Technical Data", body_style))
    story.append(Spacer(1, 10))

    story.append(Paragraph("1.0 Regenerative Cryogenic Cooling System", h2_style))
    story.append(Paragraph(
        "The Block-III propulsion unit relies on a counter-flow regenerative cooling circuit utilizing liquid methane. "
        "Coolant is delivered by the main cryo-turbopump at a nominal discharge pressure of 120 bar and routed through "
        "the nozzle jacket before chamber manifold injection. Pressure Relief Valve PRV-04 triggers at 140 bar.",
        body_style
    ))

    fig1 = create_diagram_cooling_system()
    story.append(RLImage(fig1, width=540, height=270))
    story.append(Spacer(1, 15))

    # Spec Table
    table_data = [
        ["Subsystem Parameter", "Nominal Value", "Operating Limit", "Safety Factor"],
        ["Combustion Core Temperature", "3200 K", "3450 K Max", "1.35x"],
        ["Coolant Feed Pressure", "120 Bar", "140 Bar (PRV Limit)", "1.50x"],
        ["Methane Mass Flow Rate", "45 kg/s", "52 kg/s Max", "1.25x"],
    ]
    t = Table(table_data, colWidths=[180, 120, 140, 100])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1e293b')),
        ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('BOTTOMPADDING', (0,0), (-1,0), 6),
        ('GRID', (0,0), (-1,-1), 1, colors.HexColor('#cbd5e1')),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#f8fafc')])
    ]))
    story.append(t)

    # ── PAGE 2: Avionics Power & Microcontroller Circuit ─────────────────────
    story.append(PageBreak())
    story.append(Paragraph("2.0 Avionics Power Distribution & Sensor Interfacing", h2_style))
    story.append(Paragraph(
        "Avionics instrumentation is isolated from primary 28V battery bus noise through a synchronous buck regulator U1 (LM5145). "
        "The regulated +5.0V logic rail supplies the primary Flight Controller (STM32H7). Decoupling capacitor C1 (10uF 50V) "
        "filters transient spikes across the chassis ground bus.",
        body_style
    ))

    fig2 = create_diagram_circuit_schematic()
    story.append(RLImage(fig2, width=540, height=270))
    story.append(Spacer(1, 15))

    table_data2 = [
        ["Pin Reference", "Signal Identifier", "Connected Subsystem", "Protocol"],
        ["Pin 12", "SPI_MOSI", "High-G Inertial IMU", "SPI (50 MHz)"],
        ["Pin 14", "SPI_MISO", "High-G Inertial IMU", "SPI (50 MHz)"],
        ["Pin 18", "I2C_SDA", "Chamber Thermocouple Array", "I2C Fast Mode (400 kHz)"],
        ["Rail U1", "+5.0V Regulated", "Core Logic MCU Power", "DC Supply (±1.5%)"]
    ]
    t2 = Table(table_data2, colWidths=[100, 140, 180, 120])
    t2.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1e293b')),
        ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('GRID', (0,0), (-1,-1), 1, colors.HexColor('#cbd5e1')),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#f8fafc')])
    ]))
    story.append(t2)

    # ── PAGE 3: Turbopump Operating Envelope Chart ───────────────────────────
    story.append(PageBreak())
    story.append(Paragraph("3.0 Turbopump Dynamic Operating Envelope", h2_style))
    story.append(Paragraph(
        "The performance map below defines the permissible operating domain of the cryogenic turbopump. "
        "Operating above the Red Cavitation Limit causes catastrophic impeller blade erosion. The nominal duty point "
        "is fixed at 35 kg/s at 115 bar chamber backpressure.",
        body_style
    ))

    fig3 = create_chart_telemetry()
    story.append(RLImage(fig3, width=540, height=260))
    story.append(Spacer(1, 15))

    story.append(Paragraph(
        "<b>Summary for Diagnostic Teams:</b> Any telemetry drop below 30 kg/s during burn sequence triggers automated throttle back. "
        "Review Figure 3 before authorizing main valve opening.",
        body_style
    ))

    doc.build(story)
    print(f"PDF Successfully Generated at: {pdf_path}")
    return pdf_path


if __name__ == "__main__":
    build_pdf()
