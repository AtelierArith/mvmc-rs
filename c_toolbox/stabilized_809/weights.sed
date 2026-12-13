/^  return mvmc_krylov_positive_sampler_step_mixture_rng(/,/word_count, \&step);/ {
s/^  return /  MVMCKrylovStatus result = /
/word_count, \&step);/a\
  if (!result) fprintf(stderr,"guide %llu %llu %.17g %llu %.17g\\n",(unsigned long long)rng->draws, (unsigned long long)words[0],snapshot->guide.log_guide,(unsigned long long)proposal_words[0],step.step.proposal_guide.log_guide);\
  return result;
}
/^  return mvmc_krylov_final_state_chain_step_mixture_rng(/,/word_count, \&step);/ {
s/^  return /  MVMCKrylovStatus result = /
/word_count, \&step);/a\
  if (!result) fprintf(stderr,"final %llu %llu %.17g %llu %.17g\\n",(unsigned long long)rng->draws, (unsigned long long)words[0],snapshot->final_state.log_weight,(unsigned long long)proposal_words[0],step.step.proposal_final_state.log_weight);\
  return result;
}
