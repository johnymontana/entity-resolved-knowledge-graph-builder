"""Pre-defined domain schemas for entity and relation extraction."""

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class DomainSchema:
    """Schema defining entity and relation types for a specific domain.

    Attributes:
        name: Unique identifier for this schema.
        entity_types: Mapping of entity type names to their descriptions.
            Descriptions help GLiNER2 understand what to extract.
        relation_types: Mapping of relation type names to their descriptions.

    Example:
        >>> schema = DomainSchema(
        ...     name="custom",
        ...     entity_types={"product": "Consumer products and goods"},
        ...     relation_types={"manufactured_by": "Product manufacturing relationship"}
        ... )
    """

    name: str
    entity_types: Dict[str, str]
    relation_types: Dict[str, str]

    @property
    def entity_type_names(self) -> list[str]:
        """Get list of entity type names."""
        return list(self.entity_types.keys())

    @property
    def relation_type_names(self) -> list[str]:
        """Get list of relation type names."""
        return list(self.relation_types.keys())


# =============================================================================
# News Domain Schema
# =============================================================================
NEWS_SCHEMA = DomainSchema(
    name="news",
    entity_types={
        "person": "Names of people including politicians, celebrities, executives, athletes, and public figures",
        "organization": "Companies, corporations, government agencies, NGOs, political parties, sports teams, and institutions",
        "location": "Cities, countries, states, regions, addresses, landmarks, and geographic places",
        "event": "Named events such as conferences, elections, disasters, ceremonies, sports events, and festivals",
        "date": "Specific dates, time periods, deadlines, or temporal references",
    },
    relation_types={
        "works_for": "Employment or affiliation where a person works at or for an organization",
        "located_in": "Geographic containment where an entity is situated within a location",
        "affiliated_with": "Association, membership, or partnership between entities",
        "participated_in": "Involvement or participation in an event",
        "occurred_on": "Temporal relationship linking an event to a specific date",
        "founded": "Founding or establishment of an organization by a person",
        "leads": "Leadership role where a person heads an organization",
    },
)


# =============================================================================
# Scientific/Academic Domain Schema
# =============================================================================
SCIENTIFIC_SCHEMA = DomainSchema(
    name="scientific",
    entity_types={
        "author": "Names of paper authors, researchers, scientists, and academics",
        "institution": "Universities, research labs, hospitals, companies, and organizations conducting research",
        "method": "Research methods, algorithms, techniques, frameworks, and approaches",
        "dataset": "Named datasets, benchmarks, and data collections used in research",
        "metric": "Evaluation metrics, measurements, scores, and performance indicators",
        "concept": "Scientific concepts, theories, phenomena, diseases, and technical terms",
        "tool": "Software tools, libraries, systems, and platforms used in research",
    },
    relation_types={
        "affiliated_with": "Researcher or author affiliation with an institution",
        "uses_method": "Research or study utilizing a specific method or technique",
        "evaluated_on": "Evaluation or testing performed on a specific dataset",
        "cites": "Citation or reference relationship between works or authors",
        "improves_upon": "Method or approach that enhances or builds on prior work",
        "proposes": "Author or paper introducing a new method, concept, or tool",
        "achieves": "Research achieving a specific metric or result",
        "collaborates_with": "Collaboration between researchers or institutions",
    },
)


# =============================================================================
# Business Domain Schema
# =============================================================================
BUSINESS_SCHEMA = DomainSchema(
    name="business",
    entity_types={
        "company": "Business organizations, corporations, startups, subsidiaries, and enterprises",
        "person": "Executives, founders, employees, investors, board members, and stakeholders",
        "product": "Products, services, offerings, brands, and product lines",
        "industry": "Business sectors, industries, markets, and verticals",
        "financial_metric": "Revenue, profit, valuation, funding amounts, stock prices, and financial figures",
        "location": "Headquarters locations, offices, regions, and markets",
    },
    relation_types={
        "ceo_of": "Chief executive officer relationship with a company",
        "founded": "Founder establishing or creating a company",
        "acquired": "Acquisition or purchase of one company by another",
        "competes_with": "Competition or rivalry between companies",
        "produces": "Company manufacturing or offering a product",
        "operates_in": "Company operating within an industry or market",
        "invested_in": "Investment relationship between investor and company",
        "partnered_with": "Partnership or alliance between companies",
        "headquartered_in": "Company headquarters located in a place",
        "subsidiary_of": "Ownership relationship where company owns subsidiary",
    },
)


# =============================================================================
# Entertainment Domain Schema
# =============================================================================
ENTERTAINMENT_SCHEMA = DomainSchema(
    name="entertainment",
    entity_types={
        "actor": "Film and television actors, performers, and voice actors",
        "director": "Film and television directors",
        "film": "Movies, films, documentaries, and theatrical releases",
        "tv_show": "Television series, shows, and streaming content",
        "character": "Fictional characters portrayed in films or TV shows",
        "award": "Film awards, nominations, and honors (e.g., Oscar, Emmy, Golden Globe)",
        "studio": "Production companies, studios, networks, and streaming platforms",
        "genre": "Film and TV genres (e.g., action, comedy, drama)",
    },
    relation_types={
        "acted_in": "Actor performing or appearing in a film or show",
        "directed": "Director directing a film or show",
        "played": "Actor portraying a specific character",
        "won": "Entity winning an award",
        "nominated_for": "Entity receiving a nomination for an award",
        "produced_by": "Film or show produced by a studio",
        "belongs_to_genre": "Film or show categorized in a genre",
        "sequel_to": "Film being a sequel to another film",
        "starred_in": "Actor having a starring or lead role",
    },
)


# =============================================================================
# Healthcare/Medical Domain Schema
# =============================================================================
MEDICAL_SCHEMA = DomainSchema(
    name="medical",
    entity_types={
        "disease": "Diseases, conditions, disorders, and syndromes",
        "drug": "Medications, drugs, pharmaceuticals, and treatments",
        "symptom": "Symptoms, signs, and clinical manifestations",
        "procedure": "Medical procedures, surgeries, and interventions",
        "body_part": "Anatomical structures, organs, and body parts",
        "gene": "Genes, proteins, and genetic markers",
        "organism": "Pathogens, bacteria, viruses, and organisms",
    },
    relation_types={
        "treats": "Drug or procedure treating a disease or condition",
        "causes": "Entity causing a disease, symptom, or condition",
        "associated_with": "Association between disease and symptom or risk factor",
        "affects": "Disease or condition affecting a body part",
        "inhibits": "Drug or treatment inhibiting a process or pathway",
        "interacts_with": "Drug interaction with another drug or substance",
        "diagnoses": "Procedure or test used to diagnose a condition",
    },
)


# =============================================================================
# Legal Domain Schema
# =============================================================================
LEGAL_SCHEMA = DomainSchema(
    name="legal",
    entity_types={
        "case": "Legal cases, lawsuits, and court proceedings",
        "person": "Plaintiffs, defendants, lawyers, judges, and witnesses",
        "organization": "Law firms, courts, agencies, and parties",
        "law": "Laws, statutes, regulations, and legal provisions",
        "court": "Courts, tribunals, and judicial bodies",
        "date": "Filing dates, hearing dates, and deadlines",
        "monetary_amount": "Damages, settlements, fines, and monetary awards",
    },
    relation_types={
        "filed_by": "Case filed by a plaintiff or party",
        "filed_against": "Case filed against a defendant or party",
        "represented_by": "Party represented by a lawyer or firm",
        "presided_by": "Case presided over by a judge",
        "violates": "Action violating a law or regulation",
        "decided_on": "Case decided on a specific date",
        "appealed_to": "Case appealed to a higher court",
        "awarded": "Monetary amount awarded in a case",
    },
)


# =============================================================================
# Schema Registry
# =============================================================================
SCHEMA_REGISTRY: Dict[str, DomainSchema] = {
    "news": NEWS_SCHEMA,
    "scientific": SCIENTIFIC_SCHEMA,
    "business": BUSINESS_SCHEMA,
    "entertainment": ENTERTAINMENT_SCHEMA,
    "medical": MEDICAL_SCHEMA,
    "legal": LEGAL_SCHEMA,
}


def get_schema(name: str) -> DomainSchema:
    """Get a schema by name from the registry.

    Args:
        name: Name of the schema to retrieve.

    Returns:
        The requested DomainSchema.

    Raises:
        KeyError: If schema name is not found in registry.
    """
    if name not in SCHEMA_REGISTRY:
        available = ", ".join(SCHEMA_REGISTRY.keys())
        raise KeyError(f"Schema '{name}' not found. Available schemas: {available}")
    return SCHEMA_REGISTRY[name]


def list_schemas() -> list[str]:
    """List all available schema names."""
    return list(SCHEMA_REGISTRY.keys())
