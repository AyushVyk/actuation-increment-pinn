/*---------------------------------------------------------------------------*\
    plasmaBurstForce: momentum source reproducing BurstBodyForce of
    unsteady_pinn.py (Aeolus Phase 1) exactly, in nondimensional units
    (chord = 1, U_inf = 1, rho = 1).

      f(x, z, t) = gate(t) * sum_k A exp(-lambda k) g_k(x, z) t_k
      g_k = exp(-(x - x0_k)^2 / (2 s^2)) * exp(-dz^2 / (2 zr^2)) * S(dz / m)
      s   = sigmaUp if x <= x0_k else sigmaDown;  dz = z - zSurf_k
      t_k = unit surface tangent at x0_k
      gate = S((cos(2 pi F t) - cos(pi DC)) / sharp) * (1 - exp(-DC / dcScale))
\*---------------------------------------------------------------------------*/
#ifndef plasmaBurstForce_H
#define plasmaBurstForce_H

#include "fvOption.H"
#include "vectorField.H"

namespace Foam
{
namespace fv
{

class plasmaBurstForce
:
    public option
{
    scalar Fplus_, DC_, sharp_, dcScale_;
    vectorField fSpatial_;     // spatial force per cell, gate excluded

    void computeSpatial();

public:

    TypeName("plasmaBurstForce");

    plasmaBurstForce
    (
        const word& sourceName,
        const word& modelType,
        const dictionary& dict,
        const fvMesh& mesh
    );

    scalar gate(const scalar t) const;

    virtual void addSup(fvMatrix<vector>& eqn, const label fieldi);

    virtual bool read(const dictionary& dict);
};

} // End namespace fv
} // End namespace Foam

#endif
