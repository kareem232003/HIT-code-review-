"""
GitHub GraphQL Queries for CodeReviewAI
Contains GraphQL query definitions for repository discovery and PR data collection.
"""

SEARCH_REPOSITORIES_QUERY = """
query SearchRepositories($searchQuery: String!, $first: Int!, $after: String) {
  search(query: $searchQuery, type: REPOSITORY, first: $first, after: $after) {
    repositoryCount
    pageInfo {
      hasNextPage
      endCursor
    }
    nodes {
      ... on Repository {
        id
        name
        owner {
          login
        }
        description
        stargazerCount
        forkCount
        primaryLanguage {
          name
        }
        createdAt
        updatedAt
        pullRequests(states: [OPEN, CLOSED, MERGED]) {
          totalCount
        }
      }
    }
  }
}
"""

PULL_REQUESTS_BATCH_QUERY = """
query GetPullRequestsBatch($owner: String!, $name: String!, $first: Int!, $after: String) {
  repository(owner: $owner, name: $name) {
    id
    name
    owner {
      login
    }
    primaryLanguage {
      name
    }
    stargazerCount
    forkCount
    createdAt
    updatedAt
    pullRequests(first: $first, after: $after, orderBy: {field: CREATED_AT, direction: DESC}) {
      pageInfo {
        hasNextPage
        endCursor
      }
      nodes {
        id
        number
        title
        body
        url
        createdAt
        closedAt
        merged
        mergedAt
        additions
        deletions
        changedFiles
        author {
          login
        }
        labels(first: 20) {
          nodes {
            name
          }
        }
        commits(first: 50) {
          nodes {
            commit {
              id
              message
              committedDate
              author {
                name
                user {
                  login
                }
              }
            }
          }
        }
        reviews(first: 50) {
          nodes {
            id
            state
            body
            createdAt
            author {
              login
            }
            comments(first: 50) {
              nodes {
                id
                body
                path
                position
                createdAt
              }
            }
          }
        }
        issueComments(first: 50) {
          nodes {
            id
            body
            createdAt
            author {
              login
            }
          }
        }
      }
    }
  }
}
"""
