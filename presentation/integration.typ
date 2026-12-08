#import "layouts/metropolis.typ": deck
#import "content/integration.typ": title, subtitle, institution

#show: deck.with(
  title: title,
  subtitle: subtitle,
  institution: institution,
)

#include "content/integration.typ"
