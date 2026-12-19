import os
import subprocess

root_dir = r"C:\Users\ersib\Desktop\NVIDIA"
op_dir = os.path.join(root_dir, "Object_permanence")
reports_dir = os.path.join(op_dir, "outputs", "reports")
os.makedirs(reports_dir, exist_ok=True)

svg_path = os.path.join(reports_dir, "architecture_diagram.svg")
html_path = os.path.join(reports_dir, "architecture_diagram.html")
jpg_path = os.path.join(op_dir, "architecture_diagram.jpg")
png_path = os.path.join(op_dir, "architecture_diagram_updated.png")

svg_content = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1920 1080" width="100%" height="100%" style="background-color: #0f172a; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;">

  <defs>
    <!-- Gradients -->
    <linearGradient id="header-grad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#090d16"/>
      <stop offset="50%" stop-color="#1e293b"/>
      <stop offset="100%" stop-color="#090d16"/>
    </linearGradient>

    <linearGradient id="pillar1-head" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#0284c7"/>
      <stop offset="100%" stop-color="#0369a1"/>
    </linearGradient>

    <linearGradient id="pillar2-head" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#d97706"/>
      <stop offset="100%" stop-color="#b45309"/>
    </linearGradient>

    <linearGradient id="pillar3-head" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#9333ea"/>
      <stop offset="100%" stop-color="#7e22ce"/>
    </linearGradient>

    <linearGradient id="pillar4-head" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#059669"/>
      <stop offset="100%" stop-color="#047857"/>
    </linearGradient>

    <!-- Arrow Markers -->
    <marker id="arrow-blue" viewBox="0 0 10 10" refX="6" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#0284c7" />
    </marker>
    <marker id="arrow-amber" viewBox="0 0 10 10" refX="6" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#d97706" />
    </marker>
    <marker id="arrow-purple" viewBox="0 0 10 10" refX="6" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#9333ea" />
    </marker>
    <marker id="arrow-green" viewBox="0 0 10 10" refX="6" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#059669" />
    </marker>
    <marker id="arrow-main" viewBox="0 0 10 10" refX="6" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
      <path d="M 0 1 L 9 5 L 0 9 z" fill="#38bdf8" />
    </marker>

    <!-- Drop Shadows -->
    <filter id="shadow-card" x="-4%" y="-3%" width="108%" height="108%">
      <feDropShadow dx="0" dy="8" stdDeviation="10" flood-color="#000000" flood-opacity="0.35" />
    </filter>
    <filter id="glow-badge" x="-10%" y="-10%" width="120%" height="120%">
      <feDropShadow dx="0" dy="0" stdDeviation="4" flood-color="#38bdf8" flood-opacity="0.5" />
    </filter>
  </defs>

  <!-- ============================================================== -->
  <!-- 1. HEADER BANNER                                               -->
  <!-- ============================================================== -->
  <rect x="0" y="0" width="1920" height="112" fill="url(#header-grad)" stroke="#1e293b" stroke-width="1.5" />
  
  <text x="50" y="44" fill="#ffffff" font-size="26" font-weight="800" letter-spacing="0.5">Object Permanence &amp; Physical Commonsense Evaluation Framework for AI-Generated Videos</text>
  <text x="50" y="78" fill="#94a3b8" font-size="15" font-weight="500">End-to-End System Architecture: Perception Layer, Kinematic Kalman Tracker, Persistent Memory Bank, &amp; Unified 4-Tier Verification Protocol</text>

  <!-- Status Badges in Top Right -->
  <g transform="translate(1330, 24)">
    <rect x="0" y="0" width="235" height="30" rx="15" fill="#064e3b" stroke="#10b981" stroke-width="1.5" />
    <circle cx="16" cy="15" r="5" fill="#34d399" />
    <text x="30" y="20" fill="#a7f3d0" font-size="12" font-weight="700">100% PHASE-1 IMPLEMENTED</text>

    <rect x="250" y="0" width="290" height="30" rx="15" fill="#1e1b4b" stroke="#6366f1" stroke-width="1.5" />
    <circle cx="266" cy="15" r="5" fill="#818cf8" />
    <text x="280" y="20" fill="#c7d2fe" font-size="12" font-weight="700">CUDA RTX ACCELERATED (TORCH + CLIP)</text>
  </g>

  <!-- ============================================================== -->
  <!-- MAIN CONNECTING PIPELINE ARROWS (BACKGROUND CONNECTOR BUS)     -->
  <!-- ============================================================== -->
  <!-- 1 -> 2 -->
  <path d="M 470 550 L 493 550" stroke="#38bdf8" stroke-width="4" fill="none" marker-end="url(#arrow-main)" />
  <!-- 2 -> 3 -->
  <path d="M 925 550 L 948 550" stroke="#f59e0b" stroke-width="4" fill="none" marker-end="url(#arrow-amber)" />
  <!-- 3 -> 4 -->
  <path d="M 1410 550 L 1433 550" stroke="#a855f7" stroke-width="4" fill="none" marker-end="url(#arrow-purple)" />

  <!-- ============================================================== -->
  <!-- PILLAR 1: SENSORY PERCEPTION & KALMAN TRACKING                -->
  <!-- ============================================================== -->
  <rect x="40" y="130" width="430" height="875" rx="14" fill="#ffffff" stroke="#0284c7" stroke-width="2.5" filter="url(#shadow-card)" />
  <rect x="40" y="130" width="430" height="52" rx="14" fill="url(#pillar1-head)" />
  <rect x="40" y="162" width="430" height="20" fill="#0369a1" />
  <text x="55" y="154" fill="#ffffff" font-size="16" font-weight="800" letter-spacing="0.3">1. SENSORY PERCEPTION &amp; TRACKING</text>
  <text x="55" y="174" fill="#bae6fd" font-size="11.5" font-weight="600">YOLOv8x-Worldv2 + Norfair 2D Kalman Filter + CLIP</text>

  <!-- Module 1.1: Video Ingestion -->
  <g transform="translate(60, 195)">
    <rect x="0" y="0" width="395" height="135" rx="8" fill="#f0f9ff" stroke="#7dd3fc" stroke-width="1.5" />
    <text x="16" y="26" fill="#0369a1" font-size="15" font-weight="700">1.1 Video Ingestion &amp; Streaming Pipeline</text>
    <text x="16" y="46" fill="#475569" font-size="12" font-weight="500">Tech: OpenCV (cv2.VideoCapture) + HfFileSystem Streaming</text>
    
    <rect x="12" y="58" width="371" height="65" rx="6" fill="#ffffff" stroke="#bae6fd" stroke-width="1" />
    <text x="24" y="80" fill="#0c4a6e" font-size="11.5" font-weight="600">• HTTP Tar Streaming: Zero-disk buffer extraction (VidProM)</text>
    <text x="24" y="98" fill="#0c4a6e" font-size="11.5" font-weight="600">• Decodes multi-model benchmarks (Sora, Veo3, Wanx, StepVideo)</text>
    <text x="24" y="114" fill="#64748b" font-size="11">• Normalizes FPS, spatial resolution (HxW), and frame buffers</text>
  </g>

  <!-- Arrow 1.1 -> 1.2 -->
  <path d="M 257 330 L 257 348" stroke="#0284c7" stroke-width="2.5" marker-end="url(#arrow-blue)" />

  <!-- Module 1.2: Object Detection -->
  <g transform="translate(60, 355)">
    <rect x="0" y="0" width="395" height="150" rx="8" fill="#f0f9ff" stroke="#7dd3fc" stroke-width="1.5" />
    <text x="16" y="26" fill="#0369a1" font-size="15" font-weight="700">1.2 Open-Vocabulary YOLOv8x-Worldv2</text>
    <text x="16" y="46" fill="#475569" font-size="12" font-weight="500">Tech: Ultralytics YOLO-World Foundation Detector (CUDA)</text>
    
    <rect x="12" y="58" width="371" height="80" rx="6" fill="#ffffff" stroke="#bae6fd" stroke-width="1" />
    <text x="24" y="78" fill="#0c4a6e" font-size="11.5" font-weight="600">• 140MB High-Capacity Weights: weights/yolov8x-worldv2.pt</text>
    <text x="24" y="96" fill="#0c4a6e" font-size="11.5" font-weight="600">• Physical Vocabulary Prompts: Ball, Box, Vehicle, Animal, etc.</text>
    <text x="24" y="114" fill="#0369a1" font-size="11.5" font-weight="700">• Thresholds: Conf &ge; 0.28, NMS IoU &ge; 0.35, Image Size: 640px</text>
    <text x="24" y="130" fill="#64748b" font-size="11">• Outputs BBoxes B_t = (x1, y1, x2, y2), category logits, centroids</text>
  </g>

  <!-- Arrow 1.2 -> 1.3 -->
  <path d="M 257 505 L 257 523" stroke="#0284c7" stroke-width="2.5" marker-end="url(#arrow-blue)" />

  <!-- Module 1.3: CLIP Semantic Verifier -->
  <g transform="translate(60, 530)">
    <rect x="0" y="0" width="395" height="165" rx="8" fill="#eff6ff" stroke="#93c5fd" stroke-width="1.5" />
    <text x="16" y="26" fill="#1d4ed8" font-size="15" font-weight="700">1.3 Zero-Shot CLIP Foundation Verifier</text>
    <text x="16" y="46" fill="#475569" font-size="12" font-weight="500">Tech: OpenAI CLIP ViT-B/32 on CUDA (338MB Model)</text>
    
    <rect x="12" y="58" width="371" height="95" rx="6" fill="#ffffff" stroke="#bfdbfe" stroke-width="1" />
    <text x="24" y="78" fill="#1e3a8a" font-size="11.5" font-weight="600">• Real-Time Crop Embedding: e_img &times; e_text(prompt_taxonomies)</text>
    <text x="24" y="96" fill="#1e3a8a" font-size="11.5" font-weight="600">• Resolves Animal/Object Ambiguities: Cat vs Dog, Lion vs Bear</text>
    <text x="24" y="114" fill="#1d4ed8" font-size="11.5" font-weight="700">• Biological Taxonomy Matrix: Penalizes cross-family clashes</text>
    <text x="24" y="132" fill="#15803d" font-size="11.5" font-weight="700">• Dynamic Class Correction: Prevents naive label hallucination</text>
    <text x="24" y="146" fill="#64748b" font-size="10.5">Threshold: Minimum confidence &tau; &ge; 0.35 on CUDA inference</text>
  </g>

  <!-- Arrow 1.3 -> 1.4 -->
  <path d="M 257 695 L 257 713" stroke="#0284c7" stroke-width="2.5" marker-end="url(#arrow-blue)" />

  <!-- Module 1.4: Norfair 2D Kalman Tracker -->
  <g transform="translate(60, 720)">
    <rect x="0" y="0" width="395" height="155" rx="8" fill="#f0f9ff" stroke="#7dd3fc" stroke-width="1.5" />
    <text x="16" y="26" fill="#0369a1" font-size="15" font-weight="700">1.4 Norfair 2D Kalman Multi-Object Tracker</text>
    <text x="16" y="46" fill="#475569" font-size="12" font-weight="500">Tech: Norfair (Zero-Training 2D Kalman Association)</text>
    
    <rect x="12" y="58" width="371" height="85" rx="6" fill="#ffffff" stroke="#bae6fd" stroke-width="1" />
    <text x="24" y="78" fill="#0c4a6e" font-size="11.5" font-weight="600">• Metric: Bounding Box IoU Distance (dist_thresh = 0.70)</text>
    <text x="24" y="96" fill="#0c4a6e" font-size="11.5" font-weight="600">• State Vector: x = [cx, cy, w, h, vx, vy]^T with covariance P_k</text>
    <text x="24" y="114" fill="#0369a1" font-size="11.5" font-weight="700">• Hit Counter Max: 5 frames &rarr; Fast Handover to Memory Bank</text>
    <text x="24" y="132" fill="#64748b" font-size="11">• Emits Persistent Tracklet IDs, continuous centroid trajectories</text>
  </g>

  <!-- Pillar 1 Footer Tag -->
  <rect x="60" y="890" width="395" height="100" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1" />
  <text x="75" y="915" fill="#0f172a" font-size="12.5" font-weight="700">Layer 1 Pipeline Outputs:</text>
  <text x="75" y="935" fill="#334155" font-size="11.5">• Verified Class Label, Conf Score, Centroids (cx, cy)</text>
  <text x="75" y="953" fill="#334155" font-size="11.5">• 2D Instantaneous Velocity Vectors v = [vx, vy] px/frame</text>
  <text x="75" y="971" fill="#334155" font-size="11.5">• Physical Attributes: Dominant Color, Aspect Ratio, Area</text>


  <!-- ============================================================== -->
  <!-- PILLAR 2: PERSISTENT COGNITIVE OBJECT MEMORY BANK              -->
  <!-- ============================================================== -->
  <rect x="495" y="130" width="430" height="875" rx="14" fill="#ffffff" stroke="#d97706" stroke-width="2.5" filter="url(#shadow-card)" />
  <rect x="495" y="130" width="430" height="52" rx="14" fill="url(#pillar2-head)" />
  <rect x="495" y="162" width="430" height="20" fill="#b45309" />
  <text x="510" y="154" fill="#ffffff" font-size="16" font-weight="800" letter-spacing="0.3">2. PERSISTENT COGNITIVE MEMORY BANK</text>
  <text x="510" y="174" fill="#fef3c7" font-size="11.5" font-weight="600">4-State Machine + Ballistic Dead-Reckoning + &Delta;E Audit</text>

  <!-- Module 2.1: 4-State Visibility Machine -->
  <g transform="translate(513, 195)">
    <rect x="0" y="0" width="395" height="150" rx="8" fill="#fffbeb" stroke="#fcd34d" stroke-width="1.5" />
    <text x="16" y="26" fill="#b45309" font-size="15" font-weight="700">2.1 Four-State Object Visibility Machine</text>
    <text x="16" y="46" fill="#475569" font-size="12" font-weight="500">Discrete State Machine Modeling Physical Object Existence</text>
    
    <rect x="12" y="56" width="371" height="82" rx="6" fill="#ffffff" stroke="#fde68a" stroke-width="1" />
    
    <!-- State Badges -->
    <rect x="22" y="66" width="75" height="24" rx="4" fill="#dcfce7" stroke="#16a34a" />
    <text x="60" y="82" fill="#15803d" font-size="10.5" font-weight="800" text-anchor="middle">VISIBLE</text>

    <text x="105" y="82" fill="#d97706" font-size="14" font-weight="700">&harr;</text>

    <rect x="125" y="66" width="85" height="24" rx="4" fill="#dbeafe" stroke="#2563eb" />
    <text x="167" y="82" fill="#1d4ed8" font-size="10.5" font-weight="800" text-anchor="middle">OCCLUDED</text>

    <text x="218" y="82" fill="#d97706" font-size="14" font-weight="700">&rarr;</text>

    <rect x="235" y="66" width="65" height="24" rx="4" fill="#fef9c3" stroke="#ca8a04" />
    <text x="267" y="82" fill="#a16207" font-size="9" font-weight="800" text-anchor="middle">OUT_BOUNDS</text>

    <rect x="310" y="66" width="60" height="24" rx="4" fill="#fee2e2" stroke="#dc2626" />
    <text x="340" y="82" fill="#b91c1c" font-size="9.5" font-weight="800" text-anchor="middle">LOST</text>

    <text x="24" y="108" fill="#78350f" font-size="11" font-weight="600">• VISIBLE: Actively detected by sensor/vision model</text>
    <text x="24" y="124" fill="#78350f" font-size="11" font-weight="600">• OCCLUDED: Hidden behind occluder; Dead-Reckoning active</text>
    <text x="24" y="134" fill="#64748b" font-size="10.5">OUT_OF_BOUNDS: Exited frame | LOST: Gap &gt; 90 frames expired</text>
  </g>

  <!-- Arrow 2.1 -> 2.2 -->
  <path d="M 717 345 L 717 363" stroke="#d97706" stroke-width="2.5" marker-end="url(#arrow-amber)" />

  <!-- Module 2.2: Ballistic Dead-Reckoning -->
  <g transform="translate(520, 370)">
    <rect x="0" y="0" width="395" height="155" rx="8" fill="#fffbeb" stroke="#fcd34d" stroke-width="1.5" />
    <text x="16" y="26" fill="#b45309" font-size="15" font-weight="700">2.2 Ballistic Dead-Reckoning Projection</text>
    <text x="16" y="46" fill="#475569" font-size="12" font-weight="500">Extrapolates Trajectory During Sensor Absence</text>
    
    <rect x="12" y="58" width="371" height="85" rx="6" fill="#ffffff" stroke="#fde68a" stroke-width="1" />
    <text x="24" y="78" fill="#b45309" font-size="12" font-weight="700">• Trajectory Projection: P_pred = P_last + v_smooth &times; &Delta;t</text>
    <text x="24" y="96" fill="#78350f" font-size="11.5" font-weight="600">• Velocity Exponential Smoothing: &alpha; = 0.70 pixel inertia</text>
    <text x="24" y="114" fill="#78350f" font-size="11.5" font-weight="600">• Progressive Confidence Decay: decay = 1.0 &minus; (&Delta;t / 90)</text>
    <text x="24" y="132" fill="#b45309" font-size="11.5" font-weight="700">• Ghost Bounding Box: Preserves pre-occlusion width &amp; height</text>
  </g>

  <!-- Arrow 2.2 -> 2.3 -->
  <path d="M 717 525 L 717 543" stroke="#d97706" stroke-width="2.5" marker-end="url(#arrow-amber)" />

  <!-- Module 2.3: Physical Attribute Stability -->
  <g transform="translate(520, 550)">
    <rect x="0" y="0" width="395" height="170" rx="8" fill="#fffbeb" stroke="#fcd34d" stroke-width="1.5" />
    <text x="16" y="26" fill="#b45309" font-size="15" font-weight="700">2.3 Physical Attribute Stability &amp; Morphing</text>
    <text x="16" y="46" fill="#475569" font-size="12" font-weight="500">Audits Physical Conservation Laws Across Occlusions</text>
    
    <rect x="12" y="58" width="371" height="100" rx="6" fill="#ffffff" stroke="#fde68a" stroke-width="1" />
    <text x="24" y="78" fill="#b45309" font-size="11.5" font-weight="700">• CIELAB Euclidean Distance: &Delta;E = sqrt(&Delta;L^2 + &Delta;a^2 + &Delta;b^2)</text>
    <text x="24" y="96" fill="#78350f" font-size="11.5" font-weight="600">• Chromatic Threshold: &Delta;E &le; 25.0 (CIE 1976 Metric)</text>
    <text x="24" y="114" fill="#78350f" font-size="11.5" font-weight="600">• Shape Aspect Ratio Consistency: min(AR) / max(AR) &ge; 45%</text>
    <text x="24" y="132" fill="#78350f" font-size="11.5" font-weight="600">• Volume/Scale Invariance: min(Area) / max(Area) &ge; 25%</text>
    <text x="24" y="148" fill="#b91c1c" font-size="11.5" font-weight="700">&bull; Morphing Detector: Catches Red&rarr;Blue ball shifts, shape collapse</text>
  </g>

  <!-- Arrow 2.3 -> 2.4 -->
  <path d="M 717 720 L 717 738" stroke="#d97706" stroke-width="2.5" marker-end="url(#arrow-amber)" />

  <!-- Module 2.4: Candidate Matching & Re-ID -->
  <g transform="translate(520, 745)">
    <rect x="0" y="0" width="395" height="140" rx="8" fill="#fffbeb" stroke="#fcd34d" stroke-width="1.5" />
    <text x="16" y="26" fill="#b45309" font-size="15" font-weight="700">2.4 Re-Identification Cost Matrix Associator</text>
    <text x="16" y="46" fill="#475569" font-size="12" font-weight="500">Bipartite Cost Minimization on Re-Emerging Objects</text>
    
    <rect x="12" y="58" width="371" height="72" rx="6" fill="#ffffff" stroke="#fde68a" stroke-width="1" />
    <text x="24" y="78" fill="#78350f" font-size="11.5" font-weight="600">• Composite Cost: 0.40 Spatial + 0.35 IoU + 0.25 Appearance</text>
    <text x="24" y="96" fill="#15803d" font-size="11.5" font-weight="700">• Cost &lt; 0.65 &rarr; Successful Memory Recovery (Restore Track ID)</text>
    <text x="24" y="114" fill="#b91c1c" font-size="11.5" font-weight="700">• Cost &ge; 0.65 &rarr; Identity Switch / New Entity Initialized</text>
  </g>

  <!-- Pillar 2 Footer Tag -->
  <rect x="520" y="895" width="395" height="95" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1" />
  <text x="535" y="920" fill="#0f172a" font-size="12.5" font-weight="700">Layer 2 Cognitive Outputs:</text>
  <text x="535" y="940" fill="#334155" font-size="11.5">• Ghost Bounding Boxes (Pred X1, Y1, X2, Y2) + Crosshairs</text>
  <text x="535" y="958" fill="#334155" font-size="11.5">• Recovery Events, Max Gap Survived, Dead-Reckon Error (px)</text>
  <text x="535" y="976" fill="#334155" font-size="11.5">• Physical Morphing Audit Records (Color, Shape, Scale %)</text>


  <!-- ============================================================== -->
  <!-- PILLAR 3: UNIFIED 4-TIER ACCURACY PROTOCOL                     -->
  <!-- ============================================================== -->
  <rect x="950" y="130" width="460" height="875" rx="14" fill="#ffffff" stroke="#9333ea" stroke-width="2.5" filter="url(#shadow-card)" />
  <rect x="950" y="130" width="460" height="52" rx="14" fill="url(#pillar3-head)" />
  <rect x="950" y="162" width="460" height="20" fill="#7e22ce" />
  <text x="965" y="154" fill="#ffffff" font-size="16" font-weight="800" letter-spacing="0.3">3. UNIFIED 4-TIER ACCURACY PROTOCOL</text>
  <text x="965" y="174" fill="#f3e8ff" font-size="11.5" font-weight="600">Decoupled: Evaluator Tracking Stability vs Generative Physics</text>

  <!-- Tier 1: MTA -->
  <g transform="translate(965, 195)">
    <rect x="0" y="0" width="430" height="165" rx="8" fill="#faf5ff" stroke="#d8b4fe" stroke-width="1.5" />
    <text x="16" y="24" fill="#6b21a8" font-size="14.5" font-weight="700">Tier 1: Model Tracking Accuracy (MTA %)</text>
    <text x="16" y="42" fill="#475569" font-size="11.5" font-weight="500">Evaluates Intrinsic Stability of Vision Detector &amp; Kalman Tracker</text>
    
    <rect x="12" y="52" width="406" height="103" rx="6" fill="#ffffff" stroke="#e9d5ff" stroke-width="1" />
    <text x="22" y="72" fill="#581c87" font-size="12" font-weight="800">MTA = 0.35 &times; IoUS + 0.35 &times; &mu;_conf + 0.30 &times; LCR</text>
    <text x="22" y="90" fill="#334155" font-size="11">• Consecutive IoU Smoothness (IoUS %): Frame-to-frame box overlap</text>
    <text x="22" y="106" fill="#334155" font-size="11">• Mean Spatial Jitter (&Delta;_jitter px/frame): Centroid displacement &lt; 10px</text>
    <text x="22" y="122" fill="#334155" font-size="11">• Detection Confidence &amp; Stability: &mu;_conf &plusmn; &sigma;_conf probability</text>
    <text x="22" y="138" fill="#334155" font-size="11">• Track Lifespan Coverage (LCR %) &amp; Fragmentations Count</text>
  </g>

  <!-- Tier 2: PWMA -->
  <g transform="translate(965, 370)">
    <rect x="0" y="0" width="430" height="175" rx="8" fill="#faf5ff" stroke="#d8b4fe" stroke-width="1.5" />
    <text x="16" y="24" fill="#6b21a8" font-size="14.5" font-weight="700">Tier 2: Physical World Model Accuracy (PWMA %)</text>
    <text x="16" y="42" fill="#475569" font-size="11.5" font-weight="500">Quantifies Generative AI Adherence to Physical Reality &amp; Invariance</text>
    
    <rect x="12" y="52" width="406" height="113" rx="6" fill="#ffffff" stroke="#e9d5ff" stroke-width="1" />
    <text x="22" y="72" fill="#581c87" font-size="12" font-weight="800">PWMA = 0.35(OPS) + 0.25(ID_cons) + 0.20(KTA) + 0.20(ASA)</text>
    <text x="22" y="90" fill="#334155" font-size="11">• Object Permanence Score (OPS %): Correct Re-IDs / Valid Events</text>
    <text x="22" y="106" fill="#334155" font-size="11">• Identity Consistency (ID_cons %): 1.0 &minus; (ID Switches / Tracked)</text>
    <text x="22" y="122" fill="#334155" font-size="11">• Kinematic Trajectory Accuracy (KTA %): 1.0 &minus; (e_deadreck / Diag)</text>
    <text x="22" y="138" fill="#334155" font-size="11">• Attribute &amp; Scale Stability (ASA %): Volume + Shape + Color Match</text>
    <text x="22" y="154" fill="#b91c1c" font-size="11" font-weight="700">• Physical Violation Rate (PVR): Violations per minute of AI video</text>
  </g>

  <!-- Tier 3: OVR -->
  <g transform="translate(965, 555)">
    <rect x="0" y="0" width="430" height="185" rx="8" fill="#fff7ed" stroke="#fdba74" stroke-width="1.5" />
    <text x="16" y="24" fill="#c2410c" font-size="14.5" font-weight="700">Tier 3: Occlusion Veracity Ratio (OVR %)</text>
    <text x="16" y="42" fill="#475569" font-size="11.5" font-weight="500">Filters True Barrier Occlusions from Phantom Generative Dropouts</text>
    
    <rect x="12" y="52" width="406" height="123" rx="6" fill="#ffffff" stroke="#fed7aa" stroke-width="1" />
    <text x="22" y="72" fill="#9a3412" font-size="12" font-weight="800">OVR = (&Sigma; V(e) / N_events) &times; 100%,  V(e) &isin; {0, 1}</text>
    <text x="22" y="90" fill="#334155" font-size="11" font-weight="700">• Gate 1 (Barrier Check): Overlap with occluder B_B &ge; 10% or border</text>
    <text x="22" y="106" fill="#334155" font-size="11" font-weight="700">• Gate 2 (Kinematic Timing): Duration &Delta;t plausible with W_occ / ||v||</text>
    <text x="22" y="122" fill="#334155" font-size="11" font-weight="700">• Gate 3 (Ballistic Exit): Re-emerges on physical exit side of barrier</text>
    <text x="22" y="142" fill="#15803d" font-size="11" font-weight="700">Passes 3 Gates &rarr; TRUE PHYSICAL OCCLUSION (V=1)</text>
    <text x="22" y="158" fill="#dc2626" font-size="11" font-weight="700">Fails Gates &rarr; Phantom Dropout (YOLO Miss / Generative Erase)</text>
  </g>

  <!-- Tier 4: SAI -->
  <g transform="translate(965, 750)">
    <rect x="0" y="0" width="430" height="145" rx="8" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1.5" />
    <text x="16" y="24" fill="#047857" font-size="14.5" font-weight="700">Tier 4: Semantic Alignment Index (SAI %)</text>
    <text x="16" y="42" fill="#475569" font-size="11.5" font-weight="500">Detects Consistent Misclassification &amp; Label Hallucinations</text>
    
    <rect x="12" y="52" width="406" height="83" rx="6" fill="#ffffff" stroke="#a7f3d0" stroke-width="1" />
    <text x="22" y="72" fill="#065f46" font-size="12" font-weight="800">SAI = STA(c_dom, Prompt) &times; (N_dom / N_total &times; 100%)</text>
    <text x="22" y="90" fill="#334155" font-size="11">• Semantic Target Alignment: 1.00 Exact, 0.70 Family, 0.15 Clash</text>
    <text x="22" y="106" fill="#334155" font-size="11">• Shannon Tracklet Entropy H(C) = &minus;&Sigma; p log2(p) (bits)</text>
    <text x="22" y="122" fill="#047857" font-size="11" font-weight="700">• Prevents 98.9% naive false score when Cat is labeled as Dog</text>
  </g>

  <!-- Pillar 3 Footer Tag -->
  <rect x="965" y="905" width="430" height="85" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1" />
  <text x="980" y="930" fill="#0f172a" font-size="12.5" font-weight="700">Academic Literature Foundations:</text>
  <text x="980" y="950" fill="#334155" font-size="11">• CLEAR MOT (Bernardin 2008), ByteTrack (Zhang 2022), Piaget (1954)</text>
  <text x="980" y="968" fill="#334155" font-size="11">• VBench (CVPR 2024), TOC-Bench (ICCV 2024), OpenAI CLIP (ICML 2021)</text>


  <!-- ============================================================== -->
  <!-- PILLAR 4: DELIVERABLES & MULTI-MODEL BENCHMARK                  -->
  <!-- ============================================================== -->
  <rect x="1435" y="130" width="445" height="875" rx="14" fill="#ffffff" stroke="#059669" stroke-width="2.5" filter="url(#shadow-card)" />
  <rect x="1435" y="130" width="445" height="52" rx="14" fill="url(#pillar4-head)" />
  <rect x="1435" y="162" width="445" height="20" fill="#047857" />
  <text x="1450" y="154" fill="#ffffff" font-size="16" font-weight="800" letter-spacing="0.3">4. EVALUATION DELIVERABLES &amp; SUITE</text>
  <text x="1450" y="174" fill="#d1fae5" font-size="11.5" font-weight="600">Predictive Videos + Master Benchmarks + Methodology PDF</text>

  <!-- Output 4.1: Annotated Video -->
  <g transform="translate(1450, 195)">
    <rect x="0" y="0" width="415" height="155" rx="8" fill="#f0fdf4" stroke="#86efac" stroke-width="1.5" />
    <text x="16" y="26" fill="#047857" font-size="15" font-weight="700">4.1 Predictive Annotated Video (.mp4)</text>
    <text x="16" y="46" fill="#475569" font-size="12" font-weight="500">Real-Time Cognitive Visualization Engine</text>
    
    <rect x="12" y="58" width="391" height="87" rx="6" fill="#ffffff" stroke="#bbf7d0" stroke-width="1" />
    <text x="24" y="78" fill="#065f46" font-size="11.5" font-weight="600">• Semi-Transparent Top Info HUD Bar</text>
    <text x="24" y="96" fill="#0284c7" font-size="11.5" font-weight="700">• Dashed Cyan Ghost Boxes (Occlusion Projection)</text>
    <text x="24" y="114" fill="#047857" font-size="11.5" font-weight="600">• Center Crosshairs + Alpha=0.15 Inner Fill</text>
    <text x="24" y="132" fill="#0f172a" font-size="11" font-weight="700">• Badge: [OCCLUDED] Class | ID | Gap (t-k) | Color</text>
  </g>

  <!-- Output 4.2: Master Benchmark Suite -->
  <g transform="translate(1450, 365)">
    <rect x="0" y="0" width="415" height="155" rx="8" fill="#f0fdf4" stroke="#86efac" stroke-width="1.5" />
    <text x="16" y="26" fill="#047857" font-size="15" font-weight="700">4.2 Generative Benchmark Suite</text>
    <text x="16" y="46" fill="#475569" font-size="12" font-weight="500">Evaluated Across 20+ State-of-the-Art AI Videos</text>
    
    <rect x="12" y="58" width="391" height="87" rx="6" fill="#ffffff" stroke="#bbf7d0" stroke-width="1" />
    <text x="24" y="78" fill="#065f46" font-size="11.5" font-weight="600">• OpenAI Sora (Mountain car, runners, painters)</text>
    <text x="24" y="96" fill="#065f46" font-size="11.5" font-weight="600">• Google Veo3 (Rabbit table, elastic surface mechanics)</text>
    <text x="24" y="114" fill="#065f46" font-size="11.5" font-weight="600">• Alibaba Wanx (Lion perspective, elephant, cat)</text>
    <text x="24" y="132" fill="#065f46" font-size="11.5" font-weight="600">• StepVideo, Kuaishou Kling, THUDM CogVideo</text>
  </g>

  <!-- Output 4.3: Lifecycle & CSV Logs -->
  <g transform="translate(1450, 535)">
    <rect x="0" y="0" width="415" height="155" rx="8" fill="#f0fdf4" stroke="#86efac" stroke-width="1.5" />
    <text x="16" y="26" fill="#047857" font-size="15" font-weight="700">4.3 Scientific Reports &amp; CSV Logs</text>
    <text x="16" y="46" fill="#475569" font-size="12" font-weight="500">Persistent Frame-by-Frame Data Logging</text>
    
    <rect x="12" y="58" width="391" height="87" rx="6" fill="#ffffff" stroke="#bbf7d0" stroke-width="1" />
    <text x="24" y="78" fill="#065f46" font-size="11.5" font-weight="600">• *_detections.csv: Full spatial coordinates &amp; conf</text>
    <text x="24" y="96" fill="#065f46" font-size="11.5" font-weight="600">• *_events.csv: Disappearance &amp; Re-ID audit logs</text>
    <text x="24" y="114" fill="#065f46" font-size="11.5" font-weight="600">• *_memory_lifecycle.csv: Dead-reckon projections</text>
    <text x="24" y="132" fill="#065f46" font-size="11.5" font-weight="600">• *_attribute_consistency.csv: &Delta;E &amp; shape audits</text>
  </g>

  <!-- Output 4.4: Visualizations & PDF Methodology -->
  <g transform="translate(1450, 705)">
    <rect x="0" y="0" width="415" height="175" rx="8" fill="#f0fdf4" stroke="#86efac" stroke-width="1.5" />
    <text x="16" y="26" fill="#047857" font-size="15" font-weight="700">4.4 Analytics Visualizations &amp; Reports</text>
    <text x="16" y="46" fill="#475569" font-size="12" font-weight="500">Comprehensive Visual &amp; Document Artifacts</text>
    
    <rect x="12" y="58" width="391" height="105" rx="6" fill="#ffffff" stroke="#bbf7d0" stroke-width="1" />
    <text x="24" y="78" fill="#065f46" font-size="11.5" font-weight="600">• 6-Bar Metric Bar Charts (permanence_metrics.png)</text>
    <text x="24" y="96" fill="#065f46" font-size="11.5" font-weight="600">• Trajectory Plots &amp; Event Breakdown Distributions</text>
    <text x="24" y="114" fill="#047857" font-size="11.5" font-weight="700">• Model_Accuracy_Calculation_Methodology.pdf</text>
    <text x="24" y="132" fill="#047857" font-size="11.5" font-weight="700">• AI23721_Project_Phase_1_Report.docx</text>
    <text x="24" y="148" fill="#64748b" font-size="10.5">• Master Benchmark Comparison Table &amp; Charts</text>
  </g>

  <!-- Pillar 4 Footer Tag -->
  <rect x="1450" y="895" width="415" height="95" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1" />
  <text x="1465" y="920" fill="#0f172a" font-size="12.5" font-weight="700">Automation Scripts:</text>
  <text x="1465" y="940" fill="#334155" font-size="11">• batch_run_all_benchmark_videos.py</text>
  <text x="1465" y="958" fill="#334155" font-size="11">• generate_master_benchmark_report.py</text>
  <text x="1465" y="976" fill="#334155" font-size="11">• build_accuracy_methodology_pdf.py</text>

  <!-- ============================================================== -->
  <!-- BOTTOM STATUS & LEGEND BAR                                     -->
  <!-- ============================================================== -->
  <rect x="40" y="1020" width="1840" height="42" rx="8" fill="#1e293b" stroke="#334155" stroke-width="1.5" />
  
  <text x="60" y="1046" fill="#f8fafc" font-size="13" font-weight="700">ARCHITECTURE DIAGRAM LEGEND:</text>

  <rect x="330" y="1031" width="16" height="16" rx="3" fill="#0284c7" />
  <text x="355" y="1044" fill="#cbd5e1" font-size="12" font-weight="600">Pillar 1: Sensory Perception &amp; Norfair</text>

  <rect x="650" y="1031" width="16" height="16" rx="3" fill="#d97706" />
  <text x="675" y="1044" fill="#cbd5e1" font-size="12" font-weight="600">Pillar 2: Memory Bank &amp; Physical Continuity</text>

  <rect x="1030" y="1031" width="16" height="16" rx="3" fill="#9333ea" />
  <text x="1055" y="1044" fill="#cbd5e1" font-size="12" font-weight="600">Pillar 3: Unified 4-Tier Verification Protocol</text>

  <rect x="1400" y="1031" width="16" height="16" rx="3" fill="#059669" />
  <text x="1425" y="1044" fill="#cbd5e1" font-size="12" font-weight="600">Pillar 4: Production Outputs &amp; Benchmarks</text>

  <circle cx="1780" cy="1039" r="5" fill="#34d399" />
  <text x="1795" y="1044" fill="#34d399" font-size="12" font-weight="800">100% OPERATIONAL</text>

</svg>
"""

with open(svg_path, "w", encoding="utf-8") as f:
    f.write(svg_content)

print(f"[SUCCESS] Updated SVG written to: {svg_path}")

html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Object Permanence Evaluation Framework - System Architecture Diagram</title>
    <style>
        * {{
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            background-color: #0f172a;
            color: #f8fafc;
            margin: 0;
            padding: 0;
            width: 1920px;
            height: 1080px;
            overflow: hidden;
        }}
        .slide-container {{
            width: 1920px;
            height: 1080px;
            margin: 0;
            padding: 0;
            background: #0f172a;
            border: none;
            overflow: hidden;
        }}
        svg {{
            width: 1920px;
            height: 1080px;
            display: block;
        }}
    </style>
</head>
<body>
    <div class="slide-container">
        {svg_content}
    </div>
</body>
</html>
"""

with open(html_path, "w", encoding="utf-8") as f:
    f.write(html_content)

print(f"[SUCCESS] Updated HTML written to: {html_path}")

# Now render to PNG and JPG via headless Edge
edge_path = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
if not os.path.exists(edge_path):
    edge_path = r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"

print(f"[INFO] Using Edge at: {edge_path} to render 1920x1080 screenshot...")

cmd_png = [
    edge_path,
    "--headless",
    "--disable-gpu",
    f"--screenshot={png_path}",
    "--window-size=1920,1080",
    f"file:///{html_path.replace(os.sep, '/')}"
]

res = subprocess.run(cmd_png, capture_output=True, text=True)
if os.path.exists(png_path) and os.path.getsize(png_path) > 1000:
    print(f"[SUCCESS] High-resolution PNG generated at: {png_path} ({os.path.getsize(png_path)} bytes)")
    
    # Convert PNG to JPG using PIL
    from PIL import Image
    im = Image.open(png_path).convert("RGB")
    im.save(jpg_path, "JPEG", quality=95)
    print(f"[SUCCESS] High-resolution JPG generated at: {jpg_path} ({os.path.getsize(jpg_path)} bytes)")
else:
    print(f"[ERROR] Screenshot failed. Returncode: {res.returncode}, Stderr: {res.stderr}")
