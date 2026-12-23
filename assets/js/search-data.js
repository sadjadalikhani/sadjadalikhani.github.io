// get the ninja-keys element
const ninja = document.querySelector('ninja-keys');

// add the home and posts menu items
ninja.data = [{
    id: "nav-sadjad-alikhani",
    title: "Sadjad Alikhani",
    section: "Navigation",
    handler: () => {
      window.location.href = "/";
    },
  },{id: "nav-blog",
          title: "blog",
          description: "",
          section: "Navigation",
          handler: () => {
            window.location.href = "/blog/";
          },
        },{id: "nav-publications",
          title: "publications",
          description: "Peer-reviewed papers and preprints, newest first. Full list on Google Scholar.",
          section: "Navigation",
          handler: () => {
            window.location.href = "/publications/";
          },
        },{id: "nav-projects",
          title: "projects",
          description: "Research projects spanning wireless foundation models, digital twins, and transferability.",
          section: "Navigation",
          handler: () => {
            window.location.href = "/projects/";
          },
        },{id: "nav-repositories",
          title: "repositories",
          description: "Open-source code for my research — GitHub repositories and Hugging Face model releases.",
          section: "Navigation",
          handler: () => {
            window.location.href = "/repositories/";
          },
        },{id: "nav-cv",
          title: "cv",
          description: "Curriculum vitae, publications, and selected research and teaching highlights.",
          section: "Navigation",
          handler: () => {
            window.location.href = "/cv/";
          },
        },{id: "nav-playground",
          title: "playground",
          description: "A crew of agents that build playable things — and the measurements underneath them.",
          section: "Navigation",
          handler: () => {
            window.location.href = "/playground/";
          },
        },{id: "post-in-context-learning-how-llms-learn-without-gradient-updates",
        
          title: "In-Context Learning: How LLMs Learn Without Gradient Updates",
        
        description: "The mysterious emergent ability of large language models to perform new tasks from just a handful of examples in the prompt — no gradient updates required.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/in-context-learning/";
          
        },
      },{id: "post-knowledge-distillation-teaching-small-models-to-think-big",
        
          title: "Knowledge Distillation: Teaching Small Models to Think Big",
        
        description: "How knowledge distillation, pruning, and quantization compress state-of-the-art models into deployable systems — without sacrificing capability.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/knowledge-distillation/";
          
        },
      },{id: "post-graph-neural-networks-and-foundation-models-for-science",
        
          title: "Graph Neural Networks and Foundation Models for Science",
        
        description: "How GNNs and graph-aware Transformers are enabling breakthroughs in drug discovery, materials science, and protein structure prediction.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/graph-neural-networks-foundation/";
          
        },
      },{id: "post-contrastive-self-supervised-learning-clip-simclr-and-dino",
        
          title: "Contrastive Self-Supervised Learning: CLIP, SimCLR, and DINO",
        
        description: "SimCLR, MoCo, BYOL, and DINO — the elegant mathematics of learning powerful representations by contrasting augmented views, without any labels.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/contrastive-self-supervised-learning/";
          
        },
      },{id: "post-the-transformer-architecture-a-first-principles-deep-dive",
        
          title: "The Transformer Architecture: A First-Principles Deep Dive",
        
        description: "A rigorous technical walkthrough of every sublayer in the original Transformer — the architecture underpinning virtually all modern AI.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/transformer-architecture-deep-dive/";
          
        },
      },{id: "post-mechanistic-interpretability-reverse-engineering-the-transformer",
        
          title: "Mechanistic Interpretability: Reverse-Engineering the Transformer",
        
        description: "How researchers use circuits, activation patching, and the logit lens to understand exactly what computations happen inside Transformer models.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/mechanistic-interpretability/";
          
        },
      },{id: "post-speculative-decoding-3-faster-llm-inference-for-free",
        
          title: "Speculative Decoding: 3× Faster LLM Inference for Free",
        
        description: "How speculative decoding uses a small draft model and one parallel verification pass to dramatically accelerate autoregressive inference.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/speculative-decoding/";
          
        },
      },{id: "post-sparse-autoencoders-the-dictionary-of-concepts-inside-llms",
        
          title: "Sparse Autoencoders: The Dictionary of Concepts Inside LLMs",
        
        description: "How sparse autoencoders are helping researchers discover millions of monosemantic features inside large language models — a breakthrough in AI interpretability.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/sparse-autoencoders-llm-features/";
          
        },
      },{id: "post-multimodal-foundation-models-teaching-ai-to-see-and-read-together",
        
          title: "Multimodal Foundation Models: Teaching AI to See and Read Together",
        
        description: "CLIP, LLaVA, Flamingo, and GPT-4V — how modern AI systems fuse vision and language into unified world representations.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/multimodal-foundation-models/";
          
        },
      },{id: "post-neural-scaling-laws-the-power-laws-governing-every-llm",
        
          title: "Neural Scaling Laws: The Power Laws Governing Every LLM",
        
        description: "Kaplan&#39;s and Chinchilla&#39;s scaling laws demystified — the power laws every major LLM training run is designed around.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/neural-scaling-laws/";
          
        },
      },{id: "post-chain-of-thought-why-thinking-out-loud-makes-ai-smarter",
        
          title: "Chain-of-Thought: Why Thinking Out Loud Makes AI Smarter",
        
        description: "Chain-of-thought prompting, self-consistency, Tree-of-Thoughts, and the new era of reasoning models that scale test-time compute.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/chain-of-thought-reasoning/";
          
        },
      },{id: "post-retrieval-augmented-generation-grounding-llms-in-facts",
        
          title: "Retrieval-Augmented Generation: Grounding LLMs in Facts",
        
        description: "How RAG systems combine dense vector retrieval with language model generation to produce factually grounded, up-to-date answers.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/retrieval-augmented-generation/";
          
        },
      },{id: "post-rope-and-alibi-giving-transformers-unlimited-memory",
        
          title: "RoPE and ALiBi: Giving Transformers Unlimited Memory",
        
        description: "How RoPE, ALiBi, and YaRN enable language models to handle context windows from 4 k to over 1 million tokens.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/rotary-positional-embeddings-rope/";
          
        },
      },{id: "post-lora-and-qlora-fine-tuning-70-b-models-on-a-consumer-gpu",
        
          title: "LoRA and QLoRA: Fine-Tuning 70 B Models on a Consumer GPU",
        
        description: "LoRA, QLoRA, and the PEFT ecosystem — how the intrinsic dimensionality hypothesis lets us fine-tune billion-parameter models on a single GPU.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/lora-parameter-efficient-finetuning/";
          
        },
      },{id: "post-vision-transformers-how-attention-conquered-computer-vision",
        
          title: "Vision Transformers: How Attention Conquered Computer Vision",
        
        description: "From patch embeddings to DINOv2 — the complete story of how Transformers revolutionized computer vision.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/vision-transformers-vit/";
          
        },
      },{id: "post-diffusion-models-the-probabilistic-engine-behind-generative-ai",
        
          title: "Diffusion Models: The Probabilistic Engine Behind Generative AI",
        
        description: "A rigorous but accessible walkthrough of DDPM, score matching, and latent diffusion — the mathematical backbone of Stable Diffusion and DALL·E.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/diffusion-models-deep-dive/";
          
        },
      },{id: "post-rlhf-and-dpo-teaching-language-models-to-be-helpful-and-harmless",
        
          title: "RLHF and DPO: Teaching Language Models to Be Helpful and Harmless",
        
        description: "The complete alignment pipeline — from SFT to RLHF with PPO, to Direct Preference Optimization that eliminates the reward model entirely.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/rlhf-dpo-alignment/";
          
        },
      },{id: "post-mixture-of-experts-scaling-ai-without-breaking-the-bank",
        
          title: "Mixture of Experts: Scaling AI Without Breaking the Bank",
        
        description: "How Mixture-of-Experts architectures let language models reach trillion-parameter scale while keeping per-token compute tractable.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/mixture-of-experts/";
          
        },
      },{id: "post-mamba-and-state-space-models-the-sequence-modelling-revolution",
        
          title: "Mamba and State Space Models: The Sequence Modelling Revolution",
        
        description: "State Space Models and Mamba&#39;s input-selective mechanism — linear-time sequence modelling that rivals Transformers on long sequences.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/mamba-state-space-models/";
          
        },
      },{id: "post-flash-attention-making-transformers-faster-than-ever",
        
          title: "Flash Attention: Making Transformers Faster Than Ever",
        
        description: "A deep dive into Flash Attention — the IO-aware exact attention algorithm that makes training large language models dramatically faster while using far less memory.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/flash-attention/";
          
        },
      },{id: "post-sparse-spatio-temporal-attention-ssta",
        
          title: "Sparse Spatio-Temporal Attention (SSTA)",
        
        description: "LWM-Temporal — sparse spatio-temporal attention for wireless channel representation learning",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2025/lwm-temporal/";
          
        },
      },{id: "post-large-wireless-model-lwm",
        
          title: "Large Wireless Model (LWM)",
        
        description: "LWM -- Introducing the first foundation model for wireless channels",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2025/lwm/";
          
        },
      },{id: "post-dataset-distancing",
        
          title: "Dataset Distancing",
        
        description: "An asymmetric, task-specific and task-agnostic framework for measuring distances between wireless datasets",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2025/dataset-distancing/";
          
        },
      },{id: "books-the-godfather",
          title: 'The Godfather',
          description: "",
          section: "Books",handler: () => {
              window.location.href = "/books/the_godfather/";
            },},{id: "news-started-my-phd-at-asu-under-prof-ahmed-alkhateeb",
          title: 'Started my PhD at ASU under Prof. Ahmed Alkhateeb',
          description: "",
          section: "News",},{id: "news-released-lwm-1-0-the-first-foundation-model-for-wireless-channels",
          title: 'Released LWM 1.0, the first foundation model for wireless channels',
          description: "",
          section: "News",handler: () => {
              window.location.href = "/news/announcement_2/";
            },},{id: "news-released-the-dataset-similarity-framework",
          title: 'Released the dataset similarity framework',
          description: "",
          section: "News",handler: () => {
              window.location.href = "/news/announcement_5/";
            },},{id: "news-published-the-first-digital-twin-calibration-framework",
          title: 'Published the first digital twin calibration framework',
          description: "",
          section: "News",handler: () => {
              window.location.href = "/news/announcement_3/";
            },},{id: "news-released-lwm-1-1",
          title: 'Released LWM 1.1',
          description: "",
          section: "News",handler: () => {
              window.location.href = "/news/announcement_4/";
            },},{id: "news-started-my-summer-internship-at-nokia-bell-labs",
          title: 'Started my summer internship at Nokia Bell Labs',
          description: "",
          section: "News",},{id: "news-launched-the-lwm-multi-task-optimization-challenge-2025",
          title: 'Launched the LWM multi-task optimization challenge 2025',
          description: "",
          section: "News",},{id: "news-winners-of-the-lwm-multi-task-optimization-challenge-2025-announced",
          title: 'Winners of the LWM multi-task optimization challenge 2025 announced',
          description: "",
          section: "News",handler: () => {
              window.location.href = "/news/announcement_8/";
            },},{id: "news-released-lwm-spectro",
          title: 'Released LWM-Spectro',
          description: "",
          section: "News",},{id: "news-released-lwm-temporal",
          title: 'Released LWM-Temporal',
          description: "",
          section: "News",},{id: "news-started-my-research-internship-at-teraspatial-building-the-agent-layer-of-teratwin-an-ai-driven-wireless-digital-twin",
          title: 'Started my research internship at TeraSpatial, building the agent layer of TeraTwin, an...',
          description: "",
          section: "News",},{id: "news-released-lwm-cde-a-representation-space-for-wireless-data-reasoning-and-transferability-on-arxiv",
          title: 'Released LWM-CDE, a representation space for wireless data reasoning and transferability, on arXiv...',
          description: "",
          section: "News",},{id: "news-lwm-tf-our-wireless-foundation-model-on-5g-nr-time-frequency-resource-grids-was-accepted-to-the-ieee-journal-of-selected-topics-in-signal-processing",
          title: 'LWM-TF, our wireless foundation model on 5G NR time-frequency resource grids, was accepted...',
          description: "",
          section: "News",},{id: "news-dimte-our-directed-model-transfer-estimator-for-wireless-datasets-was-accepted-at-iclr-2027",
          title: 'DiMTE, our directed model-transfer estimator for wireless datasets, was accepted at ICLR 2027...',
          description: "",
          section: "News",},{id: "projects-large-wireless-model-lwm-foundation-stack",
          title: 'Large Wireless Model (LWM) Foundation Stack',
          description: "A universal wireless representation learner covering baseband, spectrogram, and ray-tracing modalities.",
          section: "Projects",handler: () => {
              window.location.href = "/projects/1_project/";
            },},{id: "projects-digital-twin-aided-channel-estimation",
          title: 'Digital Twin Aided Channel Estimation',
          description: "Zone-specific subspace prediction and calibration strategies for RIS-assisted networks.",
          section: "Projects",handler: () => {
              window.location.href = "/projects/2_project/";
            },},{id: "projects-dataset-similarity-amp-transfer-estimation-dimte",
          title: 'Dataset Similarity &amp;amp; Transfer Estimation (DiMTE)',
          description: "Quantifying transferability between wireless datasets — from similarity metrics to DiMTE, a directed transfer-risk estimator (ICLR 2027).",
          section: "Projects",handler: () => {
              window.location.href = "/projects/3_project/";
            },},{id: "projects-lwm-multi-task-optimization-challenge-2025",
          title: 'LWM Multi-Task Optimization Challenge 2025',
          description: "A community benchmark co-organized with ITU to evaluate foundation models on real-world wireless workloads.",
          section: "Projects",handler: () => {
              window.location.href = "/projects/4_project/";
            },},{id: "projects-agentic-ai-for-wireless-digital-twins",
          title: 'Agentic AI for Wireless Digital Twins',
          description: "Agents that plan, execute, and learn from network optimization studies inside TeraTwin, an AI-driven wireless digital twin.",
          section: "Projects",handler: () => {
              window.location.href = "/projects/5_project/";
            },},{
        id: 'social-cv',
        title: 'CV',
        section: 'Socials',
        handler: () => {
          window.open("/assets/pdf/CV_Sadjad_Alikhani.pdf", "_blank");
        },
      },{
        id: 'social-email',
        title: 'email',
        section: 'Socials',
        handler: () => {
          window.open("mailto:%61%6C%69%6B%68%61%6E%69@%61%73%75.%65%64%75", "_blank");
        },
      },{
        id: 'social-github',
        title: 'GitHub',
        section: 'Socials',
        handler: () => {
          window.open("https://github.com/sadjadalikhani", "_blank");
        },
      },{
        id: 'social-linkedin',
        title: 'LinkedIn',
        section: 'Socials',
        handler: () => {
          window.open("https://www.linkedin.com/in/sadjadalikhani", "_blank");
        },
      },{
        id: 'social-rss',
        title: 'RSS Feed',
        section: 'Socials',
        handler: () => {
          window.open("/feed.xml", "_blank");
        },
      },{
        id: 'social-scholar',
        title: 'Google Scholar',
        section: 'Socials',
        handler: () => {
          window.open("https://scholar.google.com/citations?user=PKjnTR4AAAAJ", "_blank");
        },
      },{
        id: 'social-work',
        title: 'Work',
        section: 'Socials',
        handler: () => {
          window.open("https://lwm-wireless.net/", "_blank");
        },
      },{
        id: 'social-custom_social',
        title: 'Custom_social',
        section: 'Socials',
        handler: () => {
          window.open("https://huggingface.co/wi-lab", "_blank");
        },
      },{
      id: 'light-theme',
      title: 'Change theme to light',
      description: 'Change the theme of the site to Light',
      section: 'Theme',
      handler: () => {
        setThemeSetting("light");
      },
    },
    {
      id: 'dark-theme',
      title: 'Change theme to dark',
      description: 'Change the theme of the site to Dark',
      section: 'Theme',
      handler: () => {
        setThemeSetting("dark");
      },
    },
    {
      id: 'system-theme',
      title: 'Use system default theme',
      description: 'Change the theme of the site to System Default',
      section: 'Theme',
      handler: () => {
        setThemeSetting("system");
      },
    },];
