#include "plasmaBurstForce.H"
#include "fvMatrices.H"
#include "fvMesh.H"
#include "addToRunTimeSelectionTable.H"
#include "mathematicalConstants.H"

namespace Foam
{
namespace fv
{
    defineTypeNameAndDebug(plasmaBurstForce, 0);
    addToRunTimeSelectionTable(option, plasmaBurstForce, dictionary);
}
}

// Numerically stable logistic: never evaluates exp of a large positive argument
// (OpenFOAM traps floating-point overflow).
static inline Foam::scalar logistic(const Foam::scalar a)
{
    if (a >= 0)
    {
        return 1.0/(1.0 + Foam::exp(-a));
    }
    const Foam::scalar e = Foam::exp(a);
    return e/(1.0 + e);
}

void Foam::fv::plasmaBurstForce::computeSpatial()
{
    const scalar A        = coeffs_.get<scalar>("Aamp");
    const scalar sigmaUp  = coeffs_.get<scalar>("sigmaUp");
    const scalar sigmaDn  = coeffs_.get<scalar>("sigmaDown");
    const scalar zReach   = coeffs_.get<scalar>("zReach");
    const scalar wallMask = coeffs_.get<scalar>("wallMask");
    const scalar decay    = coeffs_.get<scalar>("decayRate");
    const scalarList x0(coeffs_.lookup("x0"));
    const scalarList zSurf(coeffs_.lookup("zSurf"));
    const scalarList slope(coeffs_.lookup("slope"));

    if (x0.size() != zSurf.size() || x0.size() != slope.size())
    {
        FatalErrorInFunction << "x0, zSurf and slope sizes differ" << exit(FatalError);
    }

    const vectorField& C = mesh_.C();
    fSpatial_.setSize(C.size());
    fSpatial_ = Zero;

    forAll(x0, k)
    {
        const scalar amp = A*Foam::exp(-decay*k);
        const scalar tm  = Foam::sqrt(1.0 + sqr(slope[k]));
        const vector tk(1.0/tm, slope[k]/tm, 0.0);   // (x, z) -> (x, y)

        forAll(C, i)
        {
            const scalar x  = C[i].x();
            const scalar dz = C[i].y() - zSurf[k];
            const scalar s  = (x <= x0[k]) ? sigmaUp : sigmaDn;
            const scalar g  =
                Foam::exp(-sqr(x - x0[k])/(2.0*sqr(s)))
              * Foam::exp(-sqr(dz)/(2.0*sqr(zReach)))
              * logistic(dz/wallMask);
            fSpatial_[i] += amp*g*tk;
        }
    }

    Info<< type() << ": " << name() << " peak |f| = " << max(mag(fSpatial_))
        << ", F+ = " << Fplus_ << ", DC = " << DC_ << endl;
}

Foam::fv::plasmaBurstForce::plasmaBurstForce
(
    const word& sourceName,
    const word& modelType,
    const dictionary& dict,
    const fvMesh& mesh
)
:
    option(sourceName, modelType, dict, mesh),
    Fplus_(coeffs_.get<scalar>("Fplus")),
    DC_(coeffs_.get<scalar>("DC")),
    sharp_(coeffs_.getOrDefault<scalar>("sharpness", 0.005)),
    dcScale_(coeffs_.getOrDefault<scalar>("dcScale", 0.001)),
    fSpatial_()
{
    coeffs_.readEntry("fields", fieldNames_);
    applied_.setSize(fieldNames_.size(), false);
    computeSpatial();
}

Foam::scalar Foam::fv::plasmaBurstForce::gate(const scalar t) const
{
    if (DC_ <= 0) return 0;
    const scalar phase = constant::mathematical::twoPi*Fplus_*t;
    const scalar raw =
        logistic((Foam::cos(phase) - Foam::cos(constant::mathematical::pi*DC_))/sharp_);
    return raw*(1.0 - Foam::exp(-DC_/dcScale_));
}

void Foam::fv::plasmaBurstForce::addSup(fvMatrix<vector>& eqn, const label fieldi)
{
    const scalar g = gate(mesh_.time().value());
    if (g <= 0) return;

    vectorField& src = eqn.source();
    const scalarField& V = mesh_.V();
    forAll(src, i)
    {
        src[i] -= g*V[i]*fSpatial_[i];      // same convention as buoyancyForce: +f on the RHS
    }
}

bool Foam::fv::plasmaBurstForce::read(const dictionary& dict)
{
    if (option::read(dict))
    {
        Fplus_ = coeffs_.get<scalar>("Fplus");
        DC_ = coeffs_.get<scalar>("DC");
        computeSpatial();
        return true;
    }
    return false;
}
