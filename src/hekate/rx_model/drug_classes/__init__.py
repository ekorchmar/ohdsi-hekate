"""
Contains the individual RxNorm and RxNorm Extension drug classes.

The classes do not implement any external integrity checks, e.g. verifying
consistency between DRUG_STRENGTH data for a Branded Drug and its Clinical Drug
ancestor.

However, if any checks can operate on class attributes themselves, they are
implemented. For example, the `SolidStrength` class checks that the values are
non-negative and not NaN.
"""

from rx_model.drug_classes.atom import (
    BrandName,
    DoseForm,
    Ingredient,
    PreciseIngredient,
    Supplier,
    Unit,
)
from rx_model.drug_classes.base import (
    ConceptCodeVocab,
    ConceptId,
    ConceptIdentifier,
    HierarchyNode,
)
from rx_model.drug_classes.complex import (
    BrandedDrug,
    BrandedDrugBox,
    BrandedDrugComponent,
    BrandedDrugForm,
    ClinicalDrug,
    ClinicalDrugBox,
    ClinicalDrugComponent,
    ClinicalDrugForm,
    QuantifiedBrandedBox,
    QuantifiedBrandedDrug,
    QuantifiedClinicalBox,
    QuantifiedClinicalDrug,
)
from rx_model.drug_classes.foreign import (
    BoundForeignStrength,
    ForeignDrugNode,
    ForeignNodePrototype,
    ForeignPackEntryPrototype,
    ForeignPackNode,
    ForeignPackNodePrototype,
    ForeignStrength,
    PrecedenceData,
    PseudoUnit,
)
from rx_model.drug_classes.generic import (
    DrugNode,
    PackEntry,
    PackNode,
)
from rx_model.drug_classes.marketed import (
    MarketedProductNode,
)
from rx_model.drug_classes.pack import (
    BrandedPack,
    BrandedPackBox,
    ClinicalPack,
    ClinicalPackBox,
)
from rx_model.drug_classes.relations import (
    DRUG_CLASS_PREFERENCE_ORDER,
    PACK_CLASS_PREFERENCE_ORDER,
)
from rx_model.drug_classes.strength import (
    BoundStrength,
    Concentration,
    GasPercentage,
    LiquidConcentration,
    LiquidQuantity,
    SolidStrength,
    Strength,
    UnquantifiedStrength,
)

__all__ = [
    "DRUG_CLASS_PREFERENCE_ORDER",
    "PACK_CLASS_PREFERENCE_ORDER",
    "BoundForeignStrength",
    "BoundStrength",
    "BrandName",
    "BrandedDrug",
    "BrandedDrugBox",
    "BrandedDrugComponent",
    "BrandedDrugForm",
    "BrandedPack",
    "BrandedPackBox",
    "ClinicalDrug",
    "ClinicalDrugBox",
    "ClinicalDrugComponent",
    "ClinicalDrugForm",
    "ClinicalPack",
    "ClinicalPackBox",
    "Concentration",
    "ConceptCodeVocab",
    "ConceptId",
    "ConceptIdentifier",
    "DoseForm",
    "DrugNode",
    "ForeignDrugNode",
    "ForeignNodePrototype",
    "ForeignPackEntryPrototype",
    "ForeignPackNode",
    "ForeignPackNodePrototype",
    "ForeignStrength",
    "GasPercentage",
    "HierarchyNode",
    "Ingredient",
    "LiquidConcentration",
    "LiquidQuantity",
    "MarketedProductNode",
    "PackEntry",
    "PackNode",
    "PrecedenceData",
    "PreciseIngredient",
    "PseudoUnit",
    "QuantifiedBrandedBox",
    "QuantifiedBrandedDrug",
    "QuantifiedClinicalBox",
    "QuantifiedClinicalDrug",
    "SolidStrength",
    "Strength",
    "Supplier",
    "Unit",
    "UnquantifiedStrength",
]
