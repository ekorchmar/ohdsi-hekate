import pytest
import rx_model.drug_classes.atom as a
import rx_model.drug_classes.base as b

# All fixtures exist for all of the test functions
permafixture = pytest.fixture(scope="package")


# ConceptId
## Ingredients
@permafixture
def acetaminophen():
    return a.Ingredient(b.ConceptId(1125315), "acetaminophen")


@permafixture
def paracetamol():
    return a.Ingredient(b.ConceptId(1125315), "paracetamol")


@permafixture
def haloperidol():
    return a.Ingredient(b.ConceptId(766529), "haloperidol")


## Precise Ingredients
@permafixture
def haloperidol_decanoate(haloperidol):
    return a.PreciseIngredient(
        b.ConceptId(19068898),
        "haloperidol decanoate",
        haloperidol,
    )


@permafixture
def haloperidol_etherate(haloperidol):
    return a.PreciseIngredient(
        b.ConceptId(19068899),
        "haloperidol fake pi",
        haloperidol,
    )


## Brand Names
@permafixture
def _tylenol():
    return a.BrandName(b.ConceptId(1125315), "Tylenol")


@permafixture
def advicor():
    return a.BrandName(b.ConceptId(19082896), "Advicor")


@permafixture
def bupap():
    return a.BrandName(b.ConceptId(19057227), "Bupap")


@permafixture
def oral_tablet():
    return a.DoseForm(b.ConceptId(19082573), "Oral Tablet")


@permafixture
def oral_solution():
    return a.DoseForm(b.ConceptId(19082170), "Oral Solution")


# Unit
@permafixture
def mg():
    return a.Unit(b.ConceptId(8576), "mg")


@permafixture
def ml():
    return a.Unit(b.ConceptId(8587), "ml")


# ConceptCodeVocab
## Ingredients
@permafixture
def omop_haloperidol():
    return a.Ingredient(
        b.ConceptCodeVocab("OMOP41", "RxNorm Extension"),
        "Haloperydol Kharkivdrug",
    )


@permafixture
def omop_apap_1():
    return a.Ingredient(
        b.ConceptCodeVocab("OMOP42", "RxNorm Extension"),
        "Paracetamol Darnytsia",
    )


@permafixture
def omop_apap_2():
    return a.Ingredient(
        b.ConceptCodeVocab("OMOP42", "RxNorm Extension"),
        "Paracetamol Kharkivdrug",
    )


def test_atoms_eq(
    acetaminophen,
    paracetamol,
    _tylenol,
    haloperidol,
    omop_apap_1,
    omop_apap_2,
    omop_haloperidol,
):
    # ConceptId
    assert acetaminophen == paracetamol
    assert acetaminophen != haloperidol

    # TypeError on different types
    with pytest.raises(TypeError):
        assert acetaminophen != _tylenol
    # But not on None
    assert acetaminophen is not None

    # ConceptCodeVocab
    assert omop_apap_1 == omop_apap_2
    assert omop_apap_1 != omop_haloperidol


def test_reconstructed_invariant(
    haloperidol, haloperidol_decanoate, paracetamol
):
    ing_1 = haloperidol
    ing_2 = paracetamol

    pi = haloperidol_decanoate

    assert ing_1 == pi.invariant
    assert ing_2 != pi.invariant


def test_node_interfaces_ingredient(
    acetaminophen, haloperidol, paracetamol, omop_apap_1
):
    acetaminophen_ing = acetaminophen
    haloperidol_ing = haloperidol
    paracetamol_ing = paracetamol
    omop_apap_ing = omop_apap_1

    ings = [
        acetaminophen_ing,
        haloperidol_ing,
        paracetamol_ing,
        omop_apap_ing,
    ]

    # Generic node interface is deprecated on Ingredient; must raise
    for ing in ings:
        with pytest.raises(NotImplementedError):
            ing.is_superclass_of(ing)


def test_node_interfaces_ingredient_superclass(
    acetaminophen, haloperidol, paracetamol, omop_apap_1
):
    acetaminophen_ing = acetaminophen
    haloperidol_ing = haloperidol
    paracetamol_ing = paracetamol

    # Superclass check is deprecated on Ingredient; must raise
    with pytest.raises(NotImplementedError):
        acetaminophen_ing.is_superclass_of(paracetamol_ing)
    with pytest.raises(NotImplementedError):
        acetaminophen_ing.is_superclass_of(haloperidol_ing)
    with pytest.raises(NotImplementedError):
        haloperidol_ing.is_superclass_of(acetaminophen_ing)


def test_sorting_ingredient(
    acetaminophen, paracetamol, haloperidol, omop_apap_1, omop_haloperidol
):
    # Sorted by ConceptId
    for pair in (
        # ConceptId
        (acetaminophen, haloperidol),
        # ConceptId, equal
        (acetaminophen, paracetamol),
        # ConceptCodeVocab
        (omop_apap_1, omop_haloperidol),
    ):
        small, big = sorted(pair)
        assert big.identifier >= small.identifier

    # TypeError on different types
    with pytest.raises(TypeError):
        _ = acetaminophen > omop_apap_1


if __name__ == "__main__":
    pytest.main()
