#import "layouts/metropolis.typ": deck
#import "content/content.typ": title, subtitle, institution

#show: deck.with(
  title: title,
  subtitle: subtitle,
  institution: institution,
)

#include "content/content.typ"
