"""Sample scientific paper abstracts for demonstration."""

ML_PAPER_ABSTRACTS = [
    """
    We introduce BERT, a new language representation model developed at Google AI.
    BERT is designed to pre-train deep bidirectional representations from unlabeled
    text by jointly conditioning on both left and right context in all layers. The
    model is pre-trained on English Wikipedia and BooksCorpus. As a result, the
    pre-trained BERT model can be fine-tuned with just one additional output layer
    to create state-of-the-art models for a wide range of tasks. BERT achieves new
    state-of-the-art results on the GLUE benchmark, improving the previous best
    accuracy by 7.7% absolute. Our experiments demonstrate strong performance on
    SQuAD question answering and MultiNLI natural language inference tasks.
    """,
    """
    We present GPT-3, an autoregressive language model with 175 billion parameters
    developed by OpenAI. GPT-3 achieves strong performance on many NLP benchmarks
    including TriviaQA and LAMBADA without any gradient updates or fine-tuning.
    The model demonstrates few-shot learning capabilities, achieving competitive
    results on the SuperGLUE benchmark. Our analysis shows that GPT-3 can generate
    coherent text and perform arithmetic and coding tasks. The model was trained
    on a filtered version of Common Crawl, WebText2, and Wikipedia data.
    """,
    """
    This paper introduces the Transformer architecture, which relies entirely on
    attention mechanisms dispensing with recurrence and convolutions entirely.
    The Transformer was developed by researchers at Google Brain and Google Research.
    Experiments on machine translation tasks show the Transformer achieves new
    state-of-the-art BLEU scores on the WMT 2014 English-to-German and English-to-French
    translation benchmarks. The model trains significantly faster than architectures
    based on recurrent or convolutional layers.
    """,
    """
    We propose ResNet, a residual learning framework developed at Microsoft Research
    to ease training of very deep neural networks. Our approach reformulates layers
    as learning residual functions with reference to the layer inputs, instead of
    learning unreferenced functions. ResNet won first place in the ILSVRC 2015
    classification task with a top-5 error rate of 3.57%. The architecture enables
    training networks with up to 152 layers on ImageNet while maintaining lower
    complexity than VGG nets.
    """,
    """
    We introduce CLIP (Contrastive Language-Image Pre-training) developed at OpenAI.
    CLIP learns visual concepts from natural language supervision, trained on 400
    million image-text pairs collected from the internet. The model achieves
    competitive zero-shot performance on ImageNet classification without using any
    of the 1.28 million labeled examples. Our experiments show that CLIP transfers
    effectively to over 30 different computer vision datasets.
    """,
    """
    LLaMA (Large Language Model Meta AI) is a collection of foundation language
    models developed by Meta AI. The models range from 7B to 65B parameters and
    are trained on publicly available data including CommonCrawl, C4, and GitHub.
    LLaMA-13B outperforms GPT-3 (175B) on most benchmarks despite being 10x smaller.
    We release all our models to the research community under a noncommercial license.
    """,
    """
    We present Stable Diffusion, a latent text-to-image diffusion model developed
    by CompVis, Stability AI, and RunwayML. The model operates in a compressed latent
    space of a pretrained autoencoder. Stable Diffusion achieves state-of-the-art
    results on MS-COCO image generation benchmarks with a FID score of 12.63.
    Training was performed on the LAION-5B dataset. The model enables efficient
    image synthesis on consumer GPUs with 8GB VRAM.
    """,
    """
    We introduce AlphaFold 2, a neural network system developed by DeepMind that
    predicts protein structures with atomic accuracy. AlphaFold 2 achieved a median
    GDT score of 92.4 on the CASP14 protein structure prediction challenge,
    significantly outperforming other methods. The model uses an attention-based
    architecture trained on protein sequences from UniRef90 and structures from
    the Protein Data Bank (PDB).
    """,
]

NLP_PAPER_ABSTRACTS = [
    """
    We present spaCy, an industrial-strength natural language processing library
    developed by Explosion AI. spaCy provides efficient implementations for
    tokenization, part-of-speech tagging, named entity recognition, and dependency
    parsing. Benchmarks on the OntoNotes 5.0 dataset show spaCy achieves 92.6 F1
    on English NER while being 20x faster than Stanford CoreNLP. The library
    supports over 70 languages and integrates with transformer models.
    """,
    """
    NLTK (Natural Language Toolkit) is an open-source platform for building Python
    programs to work with human language data, developed at the University of
    Pennsylvania. The toolkit provides easy-to-use interfaces to over 50 corpora
    and lexical resources including WordNet. NLTK has been cited in over 10,000
    academic papers and is widely used for teaching and research in computational
    linguistics.
    """,
]

ALL_PAPER_ABSTRACTS = ML_PAPER_ABSTRACTS + NLP_PAPER_ABSTRACTS
